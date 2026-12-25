"""Training loop for RL agents.

Provides BaseTrain, which orchestrates the rollout-update cycle:
collect experience, compute GAE, run the update_weights callable,
and repeat.
"""

import sys
import contextlib
import numpy as np
import torch
import gymnasium as gym
from dataclasses import asdict
from pathlib import Path
from tqdm import tqdm
from typing import Callable, Any
from torch import Tensor
from torch import optim
from torch.optim.lr_scheduler import LambdaLR
from zerorl.helpers.agent import BaseAgent
from zerorl.buffer import Buffer
from zerorl.config import TrainConfig, AlgoConfig
from zerorl.deploy import export_to_onnx
from zerorl.processing import NormMeanStd
from zerorl.errors import EmptyBufferError, assert_agent_contract
from zerorl.logger import PhaseProfiler, PhaseMetrics, create_logger
from zerorl.checkpoint import load_train_checkpoint, save_train_checkpoint
from zerorl.functions import (
        vectorize_env,
        processing_state,
        parse_dict_to_tensor,
        get_last_obs,
        env_step,
        is_recurrent,
        save_checkpoints,
        try_agent,
        derive_env_seeds,
        evaluate_policy)


class BaseTrain:
    """Training loop coordinating agent, environment, and weight updates.

    Orchestrates the rollout-update cycle: collect experience via
    rollout_phase(), compute GAE, run the update_weights callable,
    and repeat. Handles observation normalization, logging, and
    model saving.
    """
    def __init__(self,
                 agent: BaseAgent,
                 env: Any,
                 buffer: Buffer,
                 update_weights: Callable,
                 config: TrainConfig,
                 algo_config: AlgoConfig,
                 *,
                 evals: int = 0,
                 seeds: list[int] | None = None,
                 eval_seeds: list[int] | None = None,
                 optimizer: optim.Optimizer | None = None,
                 schedule_func: Callable[[int], float] | None = None,
                 render_mode: str | None = None,
                 require_buffer_size: int = 10):
        """Initialize the training loop.

        Args:
            agent: Neural network policy to train.
            env: Environment to collect experience from.
            buffer: Pre-allocated buffer for rollout data.
            update_weights: Callable that computes the weight update from
                collected rollout data. Signature:
                (agent, buffer, scheduler, optimizer, algo_config) -> dict[str, Tensor].
            config: Training configuration (device, paths, hyperparams).
            algo_config: Algorithm hyperparameters (passed to update_weights).
            optimizer: Optional optimizer. If None, creates Adam with algo_config.lr.
            schedule_func: Custom LR schedule function (overrides default linear decay).
                Takes current_step and returns a learning rate multiplier.
            render_mode: Render mode for the environment.
            require_buffer_size: Minimum buffer size before an update is allowed.
        """
        super().__init__()
        torch.set_float32_matmul_precision('high')
        self.config = config
        self.num_envs = self.config.num_envs
        self.agent = agent.to(self.config.device)
        assert_agent_contract(self.agent,
                        {"get_action": "Your agent should have the method `get_action`"})
        self.env = env
        if not isinstance(self.env, gym.vector.VectorEnv) and not getattr(self.env, "auto_reset", False):
            self.env = vectorize_env(self.env, num_envs = self.num_envs, render_mode = render_mode)
        self.state = Tensor()
        self.buffer = buffer
        self.is_recurrent = is_recurrent(self.agent)
        self.rnn_state: Tensor | None = None
        self.update_weights = update_weights
        self.algo_config = algo_config
        self.evals = evals
        self.optimizer: optim.Optimizer

        if optimizer is None:
            lr = getattr(self.algo_config, 'lr', 3e-4)
            self.optimizer = optim.Adam(self.agent.parameters(), lr=lr, eps=1e-5)
        else:
            self.optimizer = optimizer

        obs_ = getattr(self.env, "single_observation_space", self.env.observation_space)
        self.obs_shape = obs_.shape

        if self.obs_shape is None:
            raise ValueError("NormMeanStd requires environment with a defined observation shape")

        if schedule_func is None: schedule_func = lambda current_step: 1.0 - (current_step / self.config.num_update)
        self.scheduler = LambdaLR(self.optimizer, schedule_func)
        self.seeds = derive_env_seeds(22, self.num_envs) if seeds is None else seeds
        self.eval_seeds = derive_env_seeds(42, self.num_envs) if eval_seeds is None else eval_seeds
        self.require_buffer_size = require_buffer_size
        self.normalizer = NormMeanStd(self.obs_shape, config.device) if self.config.normalize else None
        self.current_episode_reward: Tensor | None = None
        self.episode_rewards: list[float] = []
        self.env_device = getattr(self.env, "device", "cpu")
        self.debug = self.config.debug
        self.device = self.config.device

        if self.debug:
            sys.stderr.write("\033[96mzeroRL DEBUG MODE ENABLED. torch.compile is disabled.\033[0m\n")
            torch.autograd.set_detect_anomaly(True)
            obs_space = getattr(self.env, "single_observation_space", self.env.observation_space)
            act_space = getattr(self.env, "single_action_space", self.env.action_space)
                        
            from zerorl.debug import check_tensor, check_shape, check_reward_scale
            def _env_hook(data_: dict[str, Tensor], step: int):
                for k, v in data_.items():
                    check_tensor(v, k , step)
                    if k in ["state", "next_state"]:
                        check_shape(v, (self.num_envs, *obs_space.shape), k, step)
                    elif k == "action":
                        check_shape(v, (self.num_envs, *act_space.shape), k, step)
                    else:
                        check_shape(v, (self.num_envs,), k, step)

                check_reward_scale(data_["reward"], step)

            self._hook_env_check_ = _env_hook
        else:
            self._hook_env_check_ = lambda data_, step : None

    def _bootstrap_value(self, state: Tensor, rnn_state: Tensor | None) -> Tensor:
        """V(state), given the recurrent state reached before it (recurrent agents)."""
        kwargs = {"rnn_state": rnn_state} if self.is_recurrent else {}
        return self.agent.get_action(state, **kwargs)["value"] #type: ignore[operator]

    def rollout_phase(self):
        """Collect experience by running the agent in the environment.

        Stores each transition in the buffer and bookkeeps episode-end
        rewards (terminated | truncated). Builds the per-step "final_value"
        column for GAE:
        - truncated steps: bootstrap value from get_last_obs, which reads the
          pre-reset observation (info["final_obs"] on gymnasium >= 1.0,
          info["final_observation"] on <= 0.28). Under SAME_STEP autoreset the
          observation already in next_state belongs to the NEW episode, so this
          pre-reset observation is the only correct source for the truncated
          bootstrap; it is processed with update=False so evaluation never
          moves the normalizer statistics.
        - last rollout step (done or not): bootstrap with V(next_state).
        - terminated steps: 0 (episode truly ended).

        Recurrent agents: each transition stores the state the agent acted
        from ("rnn_state"). It is zeroed when an episode ends; a truncated
        step still bootstraps with the state of the episode being cut.

        Uses self.state internally as the starting observation.
        """
        state = self.state
        if self.current_episode_reward is None:
            self.current_episode_reward = torch.zeros(self.num_envs, device = self.device)
        if self.is_recurrent and self.rnn_state is None:
            self.rnn_state = self.agent.initial_state(self.num_envs) #type: ignore[operator]

        for i in range(self.config.rollout_steps):
            state_processed = processing_state(state, self.normalizer, device = self.device)
            outputs = env_step(self.env, self.agent, state_processed, self.rnn_state)
            outputs = parse_dict_to_tensor(outputs, self.device)
            info = outputs.pop("info", {})
            next_rnn_state = outputs.pop("next_rnn_state", None)
            self._hook_env_check_(outputs, i)
            next_state =  outputs.pop("next_state")
            is_term = outputs["terminated"] > 0
            is_trunc = outputs["truncated"] > 0
            done = is_term | is_trunc
            final_value = torch.zeros(self.num_envs, device = self.device)
            if is_trunc.any():
                last_obs = get_last_obs(info, self.num_envs, self.obs_shape, self.device)
                if last_obs  is  not None:
                    with torch.inference_mode():
                        last_obs_processed = processing_state(last_obs, self.normalizer, update=False, device = self.device)
                        last_value = self._bootstrap_value(last_obs_processed, next_rnn_state)
                    final_value = torch.where(is_trunc, last_value, final_value)
            if self.is_recurrent:
                outputs["rnn_state"] = self.rnn_state
                self.rnn_state = next_rnn_state * (~done).unsqueeze(-1)
            if i == self.config.rollout_steps - 1:
                with torch.inference_mode():
                    state_processed = processing_state(next_state, self.normalizer, update=False, device=self.device)
                    val = self._bootstrap_value(state_processed, self.rnn_state)
                final_value = torch.where(done, final_value, val)
            outputs["final_value"] = final_value
            self.buffer.insert(**outputs)
            self.current_episode_reward += outputs["reward"]
            if done.any():
                finished_rewards = self.current_episode_reward[done]
                self.episode_rewards.extend(finished_rewards.tolist())
                self.current_episode_reward[done] = 0.0
            state = next_state
        self.state = state

    def _log_profile_metrics(self, step: int, metrics: PhaseMetrics):
        """Print profiling metrics for the current training step to stderr."""
        sys.stderr.write(
                f"\n\033[94m[Profile] Step {step} | FPS: {metrics.fps:.0f} | "
                f"Rollout: {metrics.rollout_ms:.1f}ms | Update: {metrics.update_ms:.1f}ms | "
                f"VRAM: {metrics.vram_allocated_gb:.2f}GB (Peak: {metrics.vram_peak_gb:.2f}GB) | "
                f"RAM: {metrics.ram_mb:.0f}MB\033[0m\n"
                )

    def _should_evals(self, step: int) -> bool:
        if self.evals <= 0:
            return False
        # On évalue tous les 'evals' steps, et obligatoirement au tout dernier step
        return step % self.evals == 0 or step == self.config.num_update - 1

    def train(
        self,
        *,
        save_model: bool = False,
        use_wandb: bool = False,
        use_tb: bool = False,
        export_onnx: bool = False,
        resume_file: str| None = None,
        save_every: int = 10):
        """Run the full training loop.

        Repeats rollout -> update_weights -> log -> clear for num_update steps.

        Args:
            save_model: Whether to save the agent weights after training.
            use_wandb: Whether to log to Weights & Biases.
            use_tb: Whether to log to TensorBoard.
            export_onnx: Whether to export a deterministic ONNX policy after training.
            resume_file: Basename (no .pt) of a checkpoint in model_save_path; when the
                file exists, training resumes at the update AFTER the saved step.
            save_every: Save a resume checkpoint every N updates when resume_file is set
                (<=0 disables periodic saving).
        """
        is_profile = self.config.profile
        is_cuda = True if str(self.device).startswith("cuda") else False
        profiler = PhaseProfiler(self.config, is_cuda = is_cuda)

        start_step, resume_bundle, logger_meta = 0, None, {"wandb_run_id": None, "tb_logdir": None}
        resume_file_path = f"{self.config.model_save_path}/{resume_file}.pt" if resume_file is not None else ""
        if resume_file is not None and Path(resume_file_path).exists():
            resume_bundle = load_train_checkpoint(resume_file_path, agent = self.agent, optimizer = self.optimizer,
                                                  scheduler = self.scheduler, normalizer = self.normalizer)
            # bundle["step"] is the last COMPLETED update: resume at the NEXT one,
            # otherwise range(start_step, ...) re-runs the saved update.
            start_step = resume_bundle["step"] + 1
            # pre-"logger" bundles have no key: keep the None defaults
            logger_meta = resume_bundle.get("logger") or logger_meta
            rs = resume_bundle.get("rollout_state") or {}
            # Environment states are not checkpointed: the envs start fresh episodes
            # below, so the partial return of the interrupted episodes is dropped.
            self.current_episode_reward = None
            self.episode_rewards = rs.get("episode_rewards", [])

        log = create_logger(self.config, self.algo_config,
                            use_wandb=use_wandb, use_tb=use_tb,
                            wandb_run_id=logger_meta.get("wandb_run_id"),
                            tb_logdir=logger_meta.get("tb_logdir"), start_step=start_step)
        # On resume, offset the seeds so the envs do not replay the initial episodes.
        reset_seeds = self.seeds if start_step == 0 else [int(s) + start_step for s in self.seeds]
        state, _ = self.env.reset(seed = reset_seeds)
        self.state = torch.as_tensor(state, dtype=torch.float32, device=self.config.device)
        self.rnn_state = None  # new episodes: start from the zero state

        # Last COMPLETED update; unchanged when there is nothing left to run.
        last_step = start_step - 1
        for step in tqdm(range(start_step, self.config.num_update)):
            if is_profile: profiler.start_phase()

            with profiler.track("rollout") if is_profile else contextlib.nullcontext():
                self.rollout_phase()

            if self.buffer.size < self.require_buffer_size: raise EmptyBufferError(self.buffer.size, self.require_buffer_size)

            if self.debug:
                self.algo_config._debug_mode = True #type: ignore
                weights_before = {k: v.clone() for k, v in self.agent.state_dict().items()}

            with profiler.track("update") if is_profile else contextlib.nullcontext():
                losses = self.update_weights(
                                agent = self.agent,
                                buffer = self.buffer,
                                scheduler = self.scheduler,
                                optimizer = self.optimizer,
                                algo_config = self.algo_config)

            if self.debug:
                weights_after = self.agent.state_dict()
                changed = any(not torch.allclose(weights_before[k], weights_after[k]) for k in weights_before)
                if not changed:
                    sys.stderr.write(
                            "\n\033[93m [DEBUG ALERT] Model weights did not change after update_weights()!\n"
                            "Did you forget to call `optimizer.step()` in your update function ?\033[0m\n"
                            )
               
            if is_profile:
                profile_data = profiler.end_phase()
                self._log_profile_metrics(step, profile_data)

            if len(self.episode_rewards) > 0:
                recent = self.episode_rewards[-10:]
                mean_reward = float(np.mean(recent))
            else:
                mean_reward = 0.0

            metrics = {"train/mean_episode_reward": mean_reward,
                       "train/learning_rate": self.optimizer.param_groups[0]['lr']}

            if self._should_evals(step):
                evaluation = evaluate_policy(self.env, self.agent, self.eval_seeds, self.normalizer, False, self.device)
                metrics["evals/mean_return"] = evaluation["mean"]
                metrics["evals/std_return"] = evaluation["std"]
            if use_wandb and is_profile:
                for k, v in asdict(profile_data).items(): metrics[f"profile/{k}"] = v
            for k, v in losses.items(): metrics[f"train/{k}"] = v
            log(metrics, step)
            self.buffer.clear()
            if resume_file is not None and save_every > 0 and (step+1) % save_every == 0:
                rollout_state = {"current_episode_reward": self.current_episode_reward,
                                 "episode_rewards": self.episode_rewards}
                save_train_checkpoint(resume_file_path, agent=self.agent, optimizer=self.optimizer,
                                      scheduler=self.scheduler, step=step, normalizer=self.normalizer,
                                      rollout_state=rollout_state, seed_base=self.seeds, logger=log)
            last_step = step

        if resume_file is not None:
            rollout_state = {"current_episode_reward": self.current_episode_reward,
                             "episode_rewards": self.episode_rewards}
            save_train_checkpoint(resume_file_path, agent=self.agent, optimizer=self.optimizer,
                                  scheduler=self.scheduler, step=last_step, normalizer=self.normalizer,
                                  rollout_state=rollout_state, seed_base=self.seeds, logger=log)
        self.env.close()
        log.close()
        if save_model: self.save()
        if export_onnx:
            example = self.state
            if not isinstance(example, Tensor) or example.numel() == 0:
                example = torch.zeros((1, *self.obs_shape), dtype=torch.float32, device="cpu")
            else:
                example = example.detach().to(device="cpu", dtype=torch.float32)
                if example.dim() == 1:
                    example = example.unsqueeze(0)
            onnx_path = Path(self.config.model_path).with_suffix(".onnx")
            export_to_onnx(
                self.agent,
                onnx_path,
                example_obs=example,
                normalizer=self.normalizer)

    def try_agent(self, iterations: int = 1, gif_path: str | None = None):
        """Evaluate the agent and save a GIF."""
        try_agent(self.env, self.agent, self.config, normalizer = self.normalizer, iterations= iterations, gif_path = gif_path)

    def save(self):
        """Save agent weights and normalizer state to disk."""
        save_checkpoints(self.agent, self.config.model_path, self.normalizer)
