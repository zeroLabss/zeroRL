"""Unit tests for factory functions (zerorl.helpers.factory)."""

import pytest
import torch
from torch import nn
from zerorl.helpers.factory import (
    get_env, get_actor_critic_buffer, ActorCriticAgent,
    get_policy_buffer, get_replay_buffer, PolicyAgent,
)
from zerorl.buffer import Buffer
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from zerorl.config import TrainConfig


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def tmp_config(tmp_path, device) -> TrainConfig:
    cfg = TrainConfig(model_name="factory_test", model_save_path=str(tmp_path), project_name="test")
    cfg.device = device
    cfg.rollout_steps = 8
    return cfg


class TestGetEnv:
    def test_get_env_returns_vector_env(self) -> None:
        env = get_env("CartPole-v1", 2, None)
        assert isinstance(env, SyncVectorEnv)
        env.close()

    def test_get_env_async_returns_async_vector_env(self) -> None:
        env = get_env("CartPole-v1", 2, None, async_envs=True)
        try:
            assert isinstance(env, AsyncVectorEnv)
        finally:
            env.close()

    def test_get_env_accepts_sequence_of_ids(self) -> None:
        env = get_env(["CartPole-v1", "CartPole-v1"], 2, None, async_envs=True)
        try:
            assert isinstance(env, AsyncVectorEnv)
            obs, _ = env.reset(seed=[0, 1])
            assert obs.shape == (2, 4)
        finally:
            env.close()

    def test_get_env_num_envs_propagates(self) -> None:
        env = get_env("CartPole-v1", 4, None)
        assert env.observation_space.shape == (4, 4)
        env.close()

    def test_get_env_render_mode_rgb_array(self) -> None:
        env = get_env("CartPole-v1", 1, "rgb_array")
        obs, _ = env.reset(seed=42)
        assert obs.shape[0] == 1
        env.close()

    def test_get_env_render_mode_none(self) -> None:
        env = get_env("CartPole-v1", 1, None)
        obs, _ = env.reset(seed=42)
        assert obs.shape[0] == 1
        env.close()


class TestGetActorCriticBuffer:
    def test_buffer_has_all_required_keys(self, tmp_config) -> None:
        buf = get_actor_critic_buffer((4,), (2,), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        expected_keys = {"state", "action", "reward", "terminated", "entropy",
                         "value", "return", "log_prob", "advantage",
                         "truncated", "final_value"}
        assert set(buf.data.keys()) == expected_keys

    def test_buffer_shapes(self, tmp_config) -> None:
        buf = get_actor_critic_buffer((4,), (2,), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        assert buf.data["state"].shape == (8, 1, 4)
        assert buf.data["action"].shape == (8, 1, 2)
        assert buf.data["reward"].shape == (8, 1)
        assert buf.data["value"].shape == (8, 1)


class TestActorCriticAgent:
    def test_forward_returns_tuple(self, device) -> None:
        agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(1, 4, device=device)
        logits, value = agent.forward(state)
        assert logits.shape == (1, 2)
        assert value.shape == (1, 1)

    def test_get_action_returns_correct_keys(self, device) -> None:
        agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(1, 4, device=device)
        result = agent.get_action(state)
        assert set(result.keys()) == {"action", "log_prob", "entropy", "value"}

    def test_hidden_layer_default(self, device) -> None:
        agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True, hidden_dim=128).to(device)
        state = torch.randn(1, 4, device=device)
        logits, _ = agent.forward(state)
        assert logits.shape == (1, 2)

    def test_get_action_value_is_squeezed_1d(self, device) -> None:
        agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(4, 4, device=device)
        result = agent.get_action(state)
        assert result["value"].dim() == 1
        assert result["value"].shape == (4,)

    def test_build_distribution_discrete_is_categorical(self, device) -> None:
        agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        logits = torch.randn(5, 2, device=device)
        dist = agent.build_distribution(logits)
        assert isinstance(dist, torch.distributions.Categorical)

    def test_build_distribution_continuous_is_normal(self, device) -> None:
        agent = ActorCriticAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        logits = torch.randn(5, 1, device=device)
        dist = agent.build_distribution(logits)
        assert isinstance(dist, torch.distributions.Normal)
        assert dist.scale.shape == (5, 1)

    def test_build_distribution_log_std_clamped_high(self, device) -> None:
        agent = ActorCriticAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        with torch.no_grad():
            agent.log_std.fill_(5.0)  # above clamp max=1.0
        dist = agent.build_distribution(torch.zeros(1, 1, device=device))
        torch.testing.assert_close(
            dist.scale, torch.full((1, 1), torch.exp(torch.tensor(1.0)), device=device)
        )

    def test_build_distribution_log_std_clamped_low(self, device) -> None:
        agent = ActorCriticAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        with torch.no_grad():
            agent.log_std.fill_(-10.0)  # below clamp min=-3.0
        dist = agent.build_distribution(torch.zeros(1, 1, device=device))
        torch.testing.assert_close(
            dist.scale,
            torch.full((1, 1), torch.exp(torch.tensor(-3.0)), device=device),
        )


class TestGetPolicyBuffer:
    def test_has_correct_keys(self, tmp_config) -> None:
        buf = get_policy_buffer((4,), (), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        expected_keys = {"state", "action", "reward", "terminated", "truncated", "log_prob"}
        assert set(buf.data.keys()) == expected_keys

    def test_shapes(self, tmp_config) -> None:
        buf = get_policy_buffer((4,), (2,), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        assert buf.data["state"].shape == (8, 1, 4)
        assert buf.data["action"].shape == (8, 1, 2)
        assert buf.data["reward"].shape == (8, 1)


class TestGetReplayBuffer:
    def test_has_correct_keys(self, tmp_config) -> None:
        buf = get_replay_buffer((4,), (), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        expected_keys = {"state", "action", "reward", "terminated", "next_state", "truncated"}
        assert set(buf.data.keys()) == expected_keys

    def test_has_next_state(self, tmp_config) -> None:
        buf = get_replay_buffer((4,), (), tmp_config.rollout_steps, tmp_config.num_envs, tmp_config.device)
        assert "next_state" in buf.data
        assert buf.data["next_state"].shape == (8, 1, 4)


class TestPolicyAgent:
    def test_discrete_forward_returns_logits(self, device) -> None:
        agent = PolicyAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(1, 4, device=device)
        logits = agent.forward(state)
        assert logits.shape == (1, 2)

    def test_continuous_forward_returns_logits(self, device) -> None:
        agent = PolicyAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        state = torch.randn(1, 3, device=device)
        logits = agent.forward(state)
        assert logits.shape == (1, 1)

    def test_discrete_get_action_keys(self, device) -> None:
        agent = PolicyAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(1, 4, device=device)
        result = agent.get_action(state)
        assert set(result.keys()) == {"action", "log_prob"}

    def test_continuous_get_action_keys(self, device) -> None:
        agent = PolicyAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        state = torch.randn(1, 3, device=device)
        result = agent.get_action(state)
        assert set(result.keys()) == {"action", "log_prob"}

    def test_discrete_builds_categorical(self, device) -> None:
        agent = PolicyAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
        state = torch.randn(1, 4, device=device)
        logits = agent.forward(state)
        dist = agent.build_distribution(logits)
        assert isinstance(dist, torch.distributions.Categorical)

    def test_continuous_builds_normal(self, device) -> None:
        agent = PolicyAgent(input_dim=3, output_dim=1, is_discrete=False).to(device)
        state = torch.randn(1, 3, device=device)
        logits = agent.forward(state)
        dist = agent.build_distribution(logits)
        assert isinstance(dist, torch.distributions.Normal)


class TestBufferDeviceProperty:
    def test_device_property(self, device) -> None:
        cfg = TrainConfig(model_name="test", model_save_path="/tmp", project_name="test")
        cfg.rollout_steps = 4
        cfg.num_envs = 1
        cfg.device = device
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={"state": (4,)}, device=cfg.device)
        assert buf.device.type == device.type


class TestEncoderIntegration:
    """Factory agents run ObservationEncoder in front of the trunk
    (commits 699d28d/17286bf/2983ae5); pin the contracts that keep the
    cross-framework reference weights valid."""

    def test_vector_agent_encoder_wiring_and_param_count(self) -> None:
        from zerorl.helpers.factory import ActorCriticAgent

        agent = ActorCriticAgent(8, 4, is_discrete=True, hidden_dim=64)
        assert agent.encoder.output_dim == agent.encoder_dim == 8
        assert sum(p.numel() for p in agent.encoder.parameters()) == 0
        # encoder is invoked exactly once per forward
        calls = [0]
        agent.encoder.register_forward_hook(
            lambda *_: calls.__setitem__(0, calls[0] + 1))
        state = torch.randn(5, 8)
        with torch.no_grad():
            logits, value = agent(state)
        assert calls[0] == 1
        assert logits.shape == (5, 4) and value.shape == (5, 1)
        # forward == manual chain over the same modules
        with torch.no_grad():
            x = agent.extract_layer(agent.encoder(state))
            m_logits, m_value = agent.actor(x), agent.critic(x)
        assert torch.equal(logits, m_logits) and torch.equal(value, m_value)
        # vector agents add NO parameters -> the 5061 shared-trunk contract
        # (4736 trunk + 260 actor + 65 critic) that benchmarks rely on holds
        assert sum(p.numel() for p in agent.parameters()) == 5061

    def test_image_agent_uses_naturecnn_and_ortho_init(self) -> None:
        from zerorl.helpers.factory import ActorCriticAgent

        agent = ActorCriticAgent((1, 84, 84), 4, is_discrete=True,
                                 hidden_dim=64)
        convs = [m for m in agent.encoder.features
                 if isinstance(m, nn.Conv2d)]
        assert len(convs) == 3
        for conv in convs:
            assert torch.isfinite(conv.weight).all()
            assert conv.weight.abs().sum() > 0          # orthogonally inited
            assert conv.bias is not None and float(conv.bias.abs().sum()) == 0
        # encoder output feeds the trunk
        assert agent.encoder.output_dim == agent.extract_layer[0].in_features
        with torch.no_grad():
            logits, value = agent(torch.rand(2, 1, 84, 84))
        assert logits.shape == (2, 4) and value.shape == (2, 1)

    def test_policy_agent_encoder_smoke(self) -> None:
        from zerorl.helpers.factory import PolicyAgent

        agent = PolicyAgent(8, 4, is_discrete=True, hidden_dim=64)
        assert agent.encoder.output_dim == 8
        with torch.no_grad():
            out = agent(torch.randn(3, 8))
        # PolicyAgent.forward returns logits only
        assert torch.is_tensor(out) and out.shape == (3, 4)

