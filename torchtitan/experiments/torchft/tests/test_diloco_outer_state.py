# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DiLoCo's outer state in full checkpoints (PanocularAI fork, FORK-DELTA.md)."""

import logging
from unittest.mock import create_autospec

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from torchft.local_sgd import DiLoCo
from torchft.manager import Manager
from torchft.work import _DummyWork

from torchtitan.experiments.torchft import checkpoint
from torchtitan.experiments.torchft.checkpoint import (
    DiLoCoOuterState,
    OUTER,
    TorchFTCheckpointManager,
)
from torchtitan.experiments.torchft.diloco.utils import module_split


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({"0": nn.Linear(3, 4), "1": nn.Linear(4, 4)})
        self.out = nn.Linear(4, 2)

    def forward(self, x):
        return self.out(torch.relu(self.layers["1"](torch.relu(self.layers["0"](x)))))


def _manager():
    manager = create_autospec(Manager)
    manager.errored.return_value = None
    manager.allreduce.side_effect = lambda t, should_quantize=False: _DummyWork(t)
    manager._use_async_quorum = False
    manager._rank0_synchronization_only = False
    committed = [0]  # as torchft's manager: a commit advances the step, which picks
    # the next fragment to sync

    def commit(*_args, **_kwargs):
        committed[0] += 1
        return True

    def load(state):
        committed[0] = state["step"]

    manager.should_commit.side_effect = commit
    manager.current_step.side_effect = lambda: committed[0]
    manager.state_dict.side_effect = lambda: {
        "step": committed[0],
        "batches_committed": 2 * committed[0],
    }
    manager.load_state_dict.side_effect = load
    return manager


def _diloco(seed: int, fragments: int = 1):
    """A DiLoCo whose fragments are built as the trainer builds them (``module_split``:
    modules under dotted names like ``layers.0``)."""
    torch.manual_seed(seed)
    model = _Model()
    parts = (
        [model]
        if fragments == 1
        else module_split(model, [["layers.0"], ["layers.1", "out"]])
    )
    inner = torch.optim.AdamW(model.parameters(), lr=1e-2)
    outers = [
        torch.optim.SGD(p.parameters(), lr=0.7, momentum=0.9, nesterov=True)
        for p in parts
    ]
    diloco = DiLoCo(_manager(), parts, inner, outers, sync_every=2 * fragments)
    return model, inner, diloco


def _step(model, inner):
    model(torch.rand(2, 3)).mean().backward()
    inner.step()
    inner.zero_grad()


def _momentum(diloco):
    return [
        f._outer_optimizer.state[p]["momentum_buffer"].clone()
        for f in diloco._fragments
        for p in f._outer_optimizer.param_groups[0]["params"]
    ]


def _reference(diloco):
    return [
        {k: v.clone() for k, v in f.original_parameters.items()}
        for f in diloco._fragments
    ]


@pytest.mark.parametrize("fragments", [1, 2])
def test_a_save_gives_a_cold_restart_the_outer_momentum_and_the_global_weights(
    tmp_path, fragments
):
    model, inner, diloco = _diloco(0, fragments)
    with diloco:
        for _ in range(2 * fragments):
            _step(model, inner)  # every fragment takes an outer step
        _step(model, inner)  # local weights move off the global
        saved = DiLoCoOuterState(diloco)
        assert all(m.abs().sum() > 0 for m in _momentum(diloco))
        dcp.save({OUTER: saved}, checkpoint_id=str(tmp_path))
        momentum, reference = _momentum(diloco), _reference(diloco)
    assert not torch.equal(
        reference[0]["layers.0.weight"], model.layers["0"].weight.detach()
    )

    _, _, fresh = _diloco(1, fragments)  # a cold restart: other weights, no momentum
    restored = DiLoCoOuterState(fresh)
    assert restored.momentum_norm() == 0
    dcp.load({OUTER: restored}, checkpoint_id=str(tmp_path))
    for got, want in zip(_momentum(fresh), momentum, strict=True):
        torch.testing.assert_close(got, want)
    torch.testing.assert_close(_reference(fresh), reference)


def test_a_resumed_replica_keeps_torchfts_step(tmp_path):
    """At a first quorum the replica at the highest step is the one healed from: a
    resumed replica must outrank a fresh one beside it, not tie with it at 0."""
    model, inner, diloco = _diloco(0, fragments=2)
    with diloco:
        for _ in range(4):
            _step(model, inner)
    assert diloco._manager.current_step() == 2
    dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=str(tmp_path))

    _, _, fresh = _diloco(1, fragments=2)
    dcp.load({OUTER: DiLoCoOuterState(fresh)}, checkpoint_id=str(tmp_path))
    fresh._manager.load_state_dict.assert_called_once_with(
        {"step": 2, "batches_committed": 4}
    )
    assert fresh._manager.current_step() == 2


def test_a_save_without_torchfts_step_starts_the_outer_state_over(tmp_path, caplog):
    """A save from before the step was kept: loading it would fail on the missing key."""
    model, inner, diloco = _diloco(0)
    with diloco:
        _step(model, inner)
        _step(model, inner)
    state = DiLoCoOuterState(diloco).state_dict()
    del state["manager"]
    dcp.save({OUTER: state}, checkpoint_id=str(tmp_path))

    _, _, fresh = _diloco(1)
    with caplog.at_level(logging.WARNING):
        _checkpointer(str(tmp_path)).track_outer_state(fresh)
    assert "holds no DiLoCo outer state" in caplog.text
    assert DiLoCoOuterState(fresh).momentum_norm() == 0
    assert fresh._manager.current_step() == 0


def test_a_reference_loaded_into_a_copy_reaches_the_fragment(tmp_path, monkeypatch):
    """Under FSDP the reference DCP loads is a GPU copy of torchft's CPU backup."""
    _, _, diloco = _diloco(0)
    dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=str(tmp_path))
    monkeypatch.setattr(checkpoint, "_placed_like", lambda local, _: local.clone())
    _, _, fresh = _diloco(1)
    dcp.load({OUTER: DiLoCoOuterState(fresh)}, checkpoint_id=str(tmp_path))
    torch.testing.assert_close(_reference(fresh), _reference(diloco))


def test_a_save_before_the_first_outer_step_loads(tmp_path):
    _, _, diloco = _diloco(0)
    dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=str(tmp_path))
    _, _, fresh = _diloco(1)
    restored = DiLoCoOuterState(fresh)
    dcp.load({OUTER: restored}, checkpoint_id=str(tmp_path))
    assert restored.momentum_norm() == 0
    torch.testing.assert_close(_reference(fresh), _reference(diloco))


def _checkpointer(resumed_from):
    manager = object.__new__(TorchFTCheckpointManager)
    manager.states = {}
    manager.exclude_from_loading = []
    manager.enable_ft_dataloader_checkpoints = False
    manager._resumed_from = resumed_from
    return manager


def test_a_resumed_trainer_gets_the_outer_state_and_an_older_save_starts_it_over(
    tmp_path, caplog
):
    model, inner, diloco = _diloco(0)
    with diloco:
        _step(model, inner)
        _step(model, inner)
        new = str(tmp_path / "new")
        dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=new)
    old = str(tmp_path / "old")
    dcp.save({"lr_scheduler": {"step": torch.tensor(8)}}, checkpoint_id=old)

    _, _, fresh = _diloco(1)
    resumed = _checkpointer(new)
    resumed.track_outer_state(fresh)
    assert isinstance(resumed.states[OUTER], DiLoCoOuterState)  # later saves keep it
    for got, want in zip(_momentum(fresh), _momentum(diloco), strict=True):
        torch.testing.assert_close(got, want)

    _, _, other = _diloco(2)
    before = _reference(other)
    with caplog.at_level(logging.WARNING):
        _checkpointer(old).track_outer_state(other)
    assert "holds no DiLoCo outer state" in caplog.text
    torch.testing.assert_close(_reference(other), before)  # its own weights stay
    assert DiLoCoOuterState(other).momentum_norm() == 0

    started = _checkpointer(None)  # a fresh start loads nothing, and saves from now on
    started.track_outer_state(other)
    assert OUTER in started.states


def test_a_save_split_into_other_fragments_starts_the_momentum_over(tmp_path, caplog):
    """A two-fragment run resumed as a one-fragment run (heterogeneous islands). It
    keeps torchft's step, so it still outranks a fresh replica at its first quorum."""
    model, inner, two = _diloco(0, fragments=2)
    with two:
        for _ in range(4):
            _step(model, inner)
    dcp.save({OUTER: DiLoCoOuterState(two)}, checkpoint_id=str(tmp_path))

    _, _, one = _diloco(1)
    before = _reference(one)
    with caplog.at_level(logging.WARNING):
        _checkpointer(str(tmp_path)).track_outer_state(one)
    assert "split into 2 fragment(s)" in caplog.text
    torch.testing.assert_close(_reference(one), before)
    assert DiLoCoOuterState(one).momentum_norm() == 0
    assert one._manager.current_step() == 2


def test_an_outer_state_in_a_remote_folder_is_read():
    """A ``://`` folder is read through fsspec, as dcp.load reads it."""
    _, _, diloco = _diloco(0)
    url = "memory://outer-state/step-1"
    dcp.save({OUTER: DiLoCoOuterState(diloco)}, storage_writer=dcp.FsspecWriter(url))
    _, _, fresh = _diloco(1)
    assert checkpoint._outer_mismatch(url, DiLoCoOuterState(fresh)) is None


def test_excluding_the_outer_state_is_allowed_before_it_is_tracked():
    manager = _checkpointer("step-1")
    manager.states = {"model": object(), "lr_scheduler": object()}
    manager.exclude_from_loading = [OUTER, "lr_scheduler"]
    assert list(manager._states_to_load(model_only=False)) == ["model"]
    manager.exclude_from_loading = [OUTER, "optimizer"]  # still refused: no such state
    with pytest.raises(ValueError, match="optimizer not found"):
        manager._states_to_load(model_only=False)
