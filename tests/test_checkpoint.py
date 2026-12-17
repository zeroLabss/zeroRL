"""Unit tests for the resume-training checkpoint system (zerorl.checkpoint)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR

from zerorl.checkpoint import (
    FORMAT_VERSION,
    load_train_checkpoint,
    save_train_checkpoint,
)
from zerorl.errors import CheckpointError
from zerorl.helpers.factory import ActorCriticAgent
from zerorl.processing import NormMeanStd


def _make():
    agent = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    sched = LambdaLR(opt, lambda s: 1.0)
    norm = NormMeanStd((3,), torch.device("cpu"))
    return agent, opt, sched, norm


class _StubLogger:
    """Duck-typed stand-in for create_logger's closure: the checkpoint
    only reads these two identity attributes."""
    wandb_run_id = "run-abc123"
    tb_logdir = "/tmp/tb-resume-run"


_LOG = _StubLogger()


def test_save_load_roundtrip_restores_agent_and_metadata(tmp_path: Path) -> None:
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=7, logger=_LOG, rollout_state={"state": torch.zeros(2)},
                          seed_base=[1, 2, 3], extra={"x": 1})
    saved = {k: v.clone() for k, v in agent.state_dict().items()}
    with torch.no_grad():
        for p in agent.parameters():
            p.add_(1.0)
    bundle = load_train_checkpoint(str(path), agent=agent, optimizer=opt,
                                   scheduler=sched)
    assert all(torch.equal(saved[k], v) for k, v in agent.state_dict().items()), \
        "agent weights not restored"
    assert bundle["step"] == 7
    assert bundle["extra"] == {"x": 1}
    assert torch.equal(bundle["rollout_state"]["state"], torch.zeros(2))
    assert [p.name for p in tmp_path.iterdir()] == ["ck.pt"], \
        "atomic save must leave no temp files"


def test_normalizer_roundtrip_and_optional_absence(tmp_path: Path) -> None:
    agent, opt, sched, norm = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          normalizer=norm, step=1, logger=_LOG, rollout_state={}, seed_base=0)
    saved_mean = norm.mean.clone()
    norm.update(torch.randn(16, 3))          # mutate the live normalizer
    assert not torch.equal(norm.mean, saved_mean)
    load_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          normalizer=norm)
    assert torch.equal(norm.mean, saved_mean), "normalizer state not restored"

    # a checkpoint saved WITHOUT a normalizer must not clobber one on load
    path2 = tmp_path / "ck2.pt"
    save_train_checkpoint(str(path2), agent=agent, optimizer=opt, scheduler=sched,
                          normalizer=None, step=2, logger=_LOG, rollout_state={}, seed_base=0)
    norm.update(torch.randn(16, 3))
    live = norm.mean.clone()
    load_train_checkpoint(str(path2), agent=agent, optimizer=opt, scheduler=sched,
                          normalizer=norm)
    assert torch.equal(norm.mean, live), "absent normalizer state must not be applied"


def test_model_class_mismatch_raises_checkpoint_error(tmp_path: Path) -> None:
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, logger=_LOG, rollout_state={}, seed_base=0)

    class OtherAgent(ActorCriticAgent):
        pass

    other = OtherAgent(3, 2, is_discrete=False, hidden_dim=8)
    with pytest.raises(CheckpointError, match="checkpoint trained with"):
        load_train_checkpoint(str(path), agent=other, optimizer=opt,
                              scheduler=sched)


def test_rng_roundtrip_restores_torch_numpy_python(tmp_path: Path) -> None:
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, logger=_LOG, rollout_state={}, seed_base=0)
    # first draws from the exact state captured at save time
    want = (torch.randn(3), np.random.rand(3), random.random())
    load_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched)
    got = (torch.randn(3), np.random.rand(3), random.random())
    assert torch.equal(want[0], got[0]), "torch RNG not restored"
    assert np.array_equal(want[1], got[1]), "numpy RNG not restored"
    assert want[2] == got[2], "python RNG not restored"


def test_optimizer_and_scheduler_state_restored(tmp_path: Path) -> None:
    agent, opt, sched, _ = _make()
    sum(p.sum() for p in agent.parameters()).backward()   # populate Adam moments
    opt.step()
    sched.step()
    saved_lr = opt.param_groups[0]["lr"]
    saved_epoch = sched.state_dict()["last_epoch"]
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, logger=_LOG, rollout_state={}, seed_base=0)

    opt.state.clear()                 # wipe runtime momentum state
    opt.param_groups[0]["lr"] = 0.5   # perturb
    sched.step()                      # perturb
    load_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched)
    assert opt.param_groups[0]["lr"] == saved_lr, "optimizer state not restored"
    assert any("exp_avg" in v for v in opt.state.values()), \
        "Adam moment tensors not repopulated"
    assert sched.state_dict()["last_epoch"] == saved_epoch, \
        "scheduler state not restored"


def test_bundle_records_format_version(tmp_path: Path) -> None:
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, logger=_LOG, rollout_state={}, seed_base=0)
    bundle = torch.load(str(path), map_location="cpu")
    assert bundle["format_version"] == FORMAT_VERSION == 2


def test_bundle_persists_logger_identity(tmp_path: Path) -> None:
    """Resume continues the same wandb run and tb logdir: the checkpoint
    must carry the logger identity that train() feeds back to create_logger."""
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, rollout_state={}, seed_base=0, logger=_LOG)
    bundle = load_train_checkpoint(str(path), agent=agent, optimizer=opt,
                                   scheduler=sched)
    assert bundle["logger"] == {"wandb_run_id": "run-abc123",
                                "tb_logdir": "/tmp/tb-resume-run"}


def test_load_rejects_incompatible_format_version(tmp_path: Path) -> None:
    """Version guard fires before any state is loaded: a wrong or missing
    format_version must raise instead of silently misreading the bundle."""
    agent, opt, sched, _ = _make()
    path = tmp_path / "ck.pt"
    save_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched,
                          step=1, logger=_LOG, rollout_state={}, seed_base=0)
    bundle = torch.load(str(path), map_location="cpu")

    bundle["format_version"] = 999
    torch.save(bundle, str(path))
    with pytest.raises(CheckpointError, match="format_version"):
        load_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched)

    del bundle["format_version"]
    torch.save(bundle, str(path))
    with pytest.raises(CheckpointError, match="format_version"):
        load_train_checkpoint(str(path), agent=agent, optimizer=opt, scheduler=sched)
