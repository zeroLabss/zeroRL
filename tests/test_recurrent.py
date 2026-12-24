"""Recurrent PPO: agent, rollout state handling, sequence building and update."""

import gymnasium as gym
import pytest
import torch
from zerorl.algorithms.ppo import easy_train_ppo
from zerorl.algorithms.ppo.ppo import build_sequences, gae_compute, ppo_loss
from zerorl.config import AlgoConfig, TrainConfig
from zerorl.deploy import DeploymentPolicy
from zerorl.functions import (_resolve_env_spec, deterministic_action, evaluate_policy,
                              get_buffer_params_model, vectorize_env)
from zerorl.helpers.factory import ActorCriticAgent

CPU = torch.device("cpu")
SEQ = 8


def _trainer(tmp_path, rnn, env="CartPole-v1", device=CPU, updates=2):
    cfg = TrainConfig(model_name="rnn", project_name="rnn", model_save_path=str(tmp_path),
                      timestamp=64 * 2 * updates, rollout_steps=64, num_envs=2, device=device)
    algo = AlgoConfig(batch_size=32, epochs=2, sequence_length=SEQ)
    return easy_train_ppo(env, cfg, algo, rnn=rnn, rnn_hidden_dim=16)


def _rollout(trainer):
    state, _ = trainer.env.reset(seed=trainer.seeds)
    trainer.state = torch.as_tensor(state, dtype=torch.float32)
    trainer.rollout_phase()
    data = trainer.buffer.get_all()
    return data, (data["terminated"] > 0) | (data["truncated"] > 0)


class TestRecurrentAgent:
    def test_default_agent_is_feed_forward(self) -> None:
        agent = ActorCriticAgent(4, 2, is_discrete=True)
        assert not agent.is_recurrent
        assert not any(name.startswith("rnn") for name in agent.state_dict())
        assert len(agent(torch.zeros(3, 4))) == 2
        assert "next_rnn_state" not in agent.get_action(torch.zeros(3, 4))

    @pytest.mark.parametrize("rnn,state_dim", [("lstm", 32), ("gru", 16)])
    def test_state_shapes(self, rnn, state_dim) -> None:
        agent = ActorCriticAgent(4, 2, is_discrete=True, rnn=rnn, rnn_hidden_dim=16)
        state = agent.initial_state(3)
        assert state.shape == (3, state_dim) and not state.any()
        out = agent.get_action(torch.randn(3, 4), rnn_state=state)
        assert out["next_rnn_state"].shape == (3, state_dim)
        assert out["value"].shape == (3,)

    @pytest.mark.parametrize("rnn", ["lstm", "gru"])
    @pytest.mark.parametrize("obs_shape", [(4,), (1, 84, 84)])
    def test_sequence_matches_step_by_step(self, rnn, obs_shape) -> None:
        batch, length = 3, 5
        input_dim = obs_shape[0] if len(obs_shape) == 1 else obs_shape
        agent = ActorCriticAgent(input_dim, 2, is_discrete=True, rnn=rnn, rnn_hidden_dim=16)
        obs = torch.rand(batch, length, *obs_shape)
        start = torch.randn(batch, agent.rnn_state_dim)
        logits, values, final = agent(obs.reshape(-1, *obs_shape), start, seq_len=length)
        state = start
        for t in range(length):
            step_logits, step_values, state = agent(obs[:, t], state)
            torch.testing.assert_close(logits.view(batch, length, -1)[:, t], step_logits)
            torch.testing.assert_close(values.view(batch, length, -1)[:, t], step_values)
        torch.testing.assert_close(final, state)

    def test_stateless_use_is_rejected(self) -> None:
        agent = ActorCriticAgent(4, 2, is_discrete=True, rnn="gru")
        with pytest.raises(ValueError, match="rnn_state"):
            agent(torch.zeros(1, 4))
        with pytest.raises(ValueError, match="deterministic_step"):
            deterministic_action(agent, torch.zeros(1, 4))
        with pytest.raises(NotImplementedError, match="recurrent"):
            DeploymentPolicy(agent)

    def test_invalid_rnn_name(self) -> None:
        with pytest.raises(ValueError, match="lstm"):
            ActorCriticAgent(4, 2, is_discrete=True, rnn="rnn")  # type: ignore[arg-type]


class TestBuildSequences:
    def test_known_split(self) -> None:
        end = torch.zeros(5, 1, dtype=torch.bool)
        end[2] = True
        index, mask = build_sequences(end, 2)
        assert [row[m].tolist() for row, m in zip(index, mask)] == [[0, 1], [2], [3, 4]]

    @pytest.mark.parametrize("length", [1, 7, 16, 200])
    def test_covers_each_step_once_within_one_episode(self, length) -> None:
        generator = torch.Generator().manual_seed(0)
        end = torch.rand(100, 3, generator=generator) < 0.1
        index, mask = build_sequences(end, length)
        assert index[mask].sort().values.tolist() == list(range(300))
        for row, m in zip(index, mask):
            steps, envs = row[m] // 3, row[m] % 3
            assert envs.unique().numel() == 1
            assert (steps.diff() == 1).all()
            assert not end[steps[:-1], envs[:-1]].any()

    def test_rejects_non_positive_length(self) -> None:
        with pytest.raises(ValueError, match="sequence_length"):
            build_sequences(torch.zeros(4, 1, dtype=torch.bool), 0)


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
class TestRecurrentTraining:
    def test_rollout_resets_state_at_episode_end(self, tmp_path, rnn) -> None:
        data, end = _rollout(_trainer(tmp_path, rnn))
        assert end[:-1].any()
        is_zero = (data["rnn_state"] == 0).all(dim=-1)
        assert is_zero[0].all()
        assert torch.equal(is_zero[1:], end[:-1])

    def test_replay_matches_rollout(self, tmp_path, rnn) -> None:
        """Unchanged weights: replayed log-probs and values equal the stored ones."""
        trainer = _trainer(tmp_path, rnn)
        data, end = _rollout(trainer)
        gae_compute(data["reward"], data["value"], data["final_value"], data["terminated"],
                    data["truncated"], trainer.buffer, trainer.algo_config)
        flat = trainer.buffer.get_all(reshape=True)
        flat["adv_norm"] = flat["advantage"]
        flat["seq_index"], flat["seq_mask"] = build_sequences(end, SEQ)
        params, buffers = get_buffer_params_model(trainer.agent)
        idx = torch.randperm(flat["seq_index"].size(0))
        losses = ppo_loss(trainer.agent, params, buffers, trainer.algo_config, flat, idx)
        adv = flat["advantage"]
        assert losses["policy_loss"].item() == pytest.approx(-adv.mean().item(), abs=1e-4)
        assert losses["value_loss"].item() == pytest.approx(0.5 * adv.pow(2).mean().item(), rel=1e-4)
        assert losses["entropy_loss"].item() == pytest.approx(flat["entropy"].mean().item(), abs=1e-5)

    def test_truncated_step_bootstraps_with_episode_state(self, tmp_path, rnn, monkeypatch) -> None:
        trainer = _trainer(tmp_path, rnn, env=lambda: gym.make("CartPole-v1", max_episode_steps=5))
        states = []
        original = trainer._bootstrap_value
        monkeypatch.setattr(trainer, "_bootstrap_value",
                            lambda s, h: states.append(h.clone()) or original(s, h))
        data, _ = _rollout(trainer)
        assert (data["truncated"] > 0).any()
        assert states[0].any(dim=-1).all()

    @pytest.mark.gpu
    @pytest.mark.parametrize("env", ["CartPole-v1", "Pendulum-v1"])
    def test_train_eval_and_resume(self, tmp_path, rnn, env) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        trainer = _trainer(tmp_path, rnn, env=env, device=device)
        before = {k: v.clone() for k, v in trainer.agent.state_dict().items()}
        trainer.train(resume_file="ck")
        after = trainer.agent.state_dict()
        assert all(torch.isfinite(v).all() for v in after.values())
        assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("rnn"))
        result = evaluate_policy(trainer.env, trainer.agent, [0], None, False, device)
        assert len(result["returns"]) == 1
        longer = _trainer(tmp_path, rnn, env=env, device=device, updates=3)
        longer.train(resume_file="ck")
        assert torch.load(tmp_path / "ck.pt", map_location="cpu")["step"] == 2

    def test_try_agent_writes_gif(self, tmp_path, rnn) -> None:
        pytest.importorskip("pygame")  # CartPole rendering; absent from the GPU CI runner
        trainer = _trainer(tmp_path, rnn)
        trainer.try_agent(gif_path=str(tmp_path / "gif"))
        assert (tmp_path / "gif_0.gif").is_file()


class TestEvalObservations:
    """Eval/GIF envs must produce the observations the agent was trained on."""

    def test_reward_wrapper_applies_to_training_only(self, tmp_path) -> None:
        cfg = TrainConfig(model_name="w", project_name="w", model_save_path=str(tmp_path),
                          timestamp=64, rollout_steps=32, num_envs=2, device=CPU)
        trainer = easy_train_ppo("CartPole-v1", cfg, AlgoConfig(), extra_wrappers=[
            (gym.wrappers.TransformReward, {"func": lambda r: r * 0.05})])
        data, _ = _rollout(trainer)
        torch.testing.assert_close(data["reward"], torch.full_like(data["reward"], 0.05))
        result = evaluate_policy(trainer.env, trainer.agent, [0], None, False, CPU)
        assert result["mean"] >= 5  # raw rewards: 1 per step

    def test_frame_stack_is_replayed(self) -> None:
        env = vectorize_env("CartPole-v1", num_envs=1, frame_stack=3)
        single = _resolve_env_spec(env, render_mode="rgb_array")()
        assert single.observation_space.shape == env.single_observation_space.shape == (3, 4)

    @pytest.mark.parametrize("frame_stack,channels", [(None, 4), (1, 1)])
    def test_atari_preprocessing_is_replayed(self, frame_stack, channels) -> None:
        pytest.importorskip("ale_py")
        pytest.importorskip("cv2")
        env = vectorize_env("ALE/AirRaid-v5", num_envs=1, frame_stack=frame_stack)
        single = _resolve_env_spec(env, render_mode="rgb_array")()
        assert single.observation_space.shape == env.single_observation_space.shape == (channels, 84, 84)
