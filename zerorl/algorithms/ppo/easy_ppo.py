"""One-call PPO quickstart.

Provides easy_train_ppo() which wires together agent, environment, buffer,
and PPO update into a ready-to-train BaseTrain instance.
"""

from typing import Callable, Literal
from torch import optim
from zerorl.helpers.factory import get_env, get_actor_critic_buffer, ActorCriticAgent
from zerorl.helpers.train import BaseTrain
from zerorl.algorithms.ppo import ppo_func, gae_compute
from zerorl.config import TrainConfig, AlgoConfig
from zerorl.helpers.agent import BaseAgent
from zerorl.helpers.env import BaseEnv
from zerorl.functions import get_obs_act, is_recurrent, set_seed

def easy_train_ppo(env_spec: str | Callable | BaseEnv, 
                    config: TrainConfig,
                    algo_config: AlgoConfig,
                    *,
                    agent: BaseAgent | None = None,
                    hidden_layer: int = 64,
                    rnn: Literal["lstm", "gru"] | None = None,
                    rnn_hidden_dim: int = 256,
                    frame_stack: int | None = None,
                    extra_wrappers: list[tuple[type, dict]] | None = None,
                    evals: int = 0,
                    seed: int = 22,
                    optimizer: optim.Optimizer | None = None,
                    schedule_func: Callable[[int], float] | None = None,
                    render_mode: str | None = None):
    """Create and return a BaseTrain instance with PPO wiring.

    Automatically builds the environment, agent, buffer, and update function.

    Args:
        env_spec: Gymnasium env ID string, BaseEnv subclass/instance, or callable.
        config: Training configuration (device, paths, timesteps).
        algo_config: Algorithm hyperparameters (lr, gamma, clip_eps, etc.).
        hidden_layer: Hidden layer size for the default ActorCriticAgent.
        rnn: "lstm" or "gru" to make the default agent recurrent (see
            AlgoConfig.sequence_length for the truncated-BPTT length).
        rnn_hidden_dim: Recurrent hidden size of the default agent.
        frame_stack: Stacked frames (None = 4 for ALE/ envs, no stacking otherwise).
        extra_wrappers: (wrapper class, kwargs) pairs applied to the training envs
            only, e.g. reward clipping: evaluation keeps the raw rewards. Do not
            use it for wrappers that change the observations.
        render_mode: Render mode for the environment.
        agent: Custom agent (overrides the default ActorCriticAgent).
        optimizer: Custom optimizer (overrides default Adam).
        schedule_func: Custom LR schedule function (overrides default linear decay).

    Returns:
        BaseTrain instance ready for .train() or .test().
    """
    if agent is not None and rnn is not None:
        raise ValueError("rnn configures the default agent; build your custom agent with its own recurrent layer")
    seeds = set_seed(seed, config.num_envs)
    env = get_env(env_spec, config.num_envs, render_mode, frame_stack, extra_wrappers)
    obs_dim, act_dim, n_obs, n_act, is_discrete = get_obs_act(env)

    if agent is not None:
        agent = agent
    else:
        agent = ActorCriticAgent(n_obs, n_act, is_discrete, hidden_layer, rnn=rnn, rnn_hidden_dim=rnn_hidden_dim) #type: ignore

    rnn_state_dim = agent.rnn_state_dim if is_recurrent(agent) else 0
    buffer = get_actor_critic_buffer(obs_dim, act_dim, config.rollout_steps, config.num_envs, config.device, rnn_state_dim) #type: ignore

    def easy_update_weights(agent, buffer, scheduler, optimizer, algo_config):
        """Compute GAE advantages then run PPO update."""
        data = buffer.get_all()
        gae_compute(data["reward"], data["value"], data["final_value"], data["terminated"], data["truncated"], buffer, algo_config)
        return ppo_func(agent, optimizer, buffer, algo_config, scheduler)

    train = BaseTrain(
            agent = agent,
            env = env,
            buffer = buffer,
            update_weights = easy_update_weights,
            config = config,
            algo_config = algo_config,
            evals = evals,
            seeds = seeds,
            optimizer = optimizer,
            schedule_func = schedule_func,
            render_mode = render_mode)
    return train
