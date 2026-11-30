"""Tests for zerorl.deploy (ONNX deployment primitives)."""

import pytest
import torch
from torch import nn

from zerorl.helpers.factory import ActorCriticAgent
from zerorl.functions import deterministic_action, processing_state
from zerorl.processing import NormMeanStd
from zerorl.deploy import DeploymentPolicy


@pytest.fixture
def device():
    return torch.device("cpu")


def test_deployment_policy_discrete_matches_deterministic_action(device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    obs = torch.randn(3, 4, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    with torch.no_grad():
        got = policy(obs)
        expected = deterministic_action(agent, obs)
    assert torch.equal(got, expected)


def test_deployment_policy_continuous_matches_deterministic_action(device):
    agent = ActorCriticAgent(input_dim=3, output_dim=2, is_discrete=False).to(device)
    agent.eval()
    obs = torch.randn(2, 3, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    with torch.no_grad():
        got = policy(obs)
        expected = deterministic_action(agent, obs)
    assert torch.allclose(got, expected, atol=1e-6)


def test_deployment_policy_with_normalizer_matches_processing_pipeline(device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    normalizer = NormMeanStd((4,), device=device)
    raw = torch.randn(5, 4, device=device)
    normalizer.update(raw)
    policy = DeploymentPolicy(agent, normalizer=normalizer, example_obs=raw)
    with torch.no_grad():
        got = policy(raw)
        processed = processing_state(raw, normalizer=normalizer, update=False, device=device)
        expected = deterministic_action(agent, processed)
    assert torch.equal(got, expected)


def test_deployment_policy_rejects_agent_without_build_distribution(device):
    class Bad(nn.Module):
        def forward(self, x):
            return x

    with pytest.raises((TypeError, AssertionError, ValueError)):
        DeploymentPolicy(Bad(), normalizer=None)
