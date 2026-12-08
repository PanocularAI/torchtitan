# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A tied checkpoint loads into an untied model (PanocularAI fork, FORK-DELTA.md).

The tie flag comes from the checkpoint's config.json, not the model config, so
an untied model asks a tied checkpoint for no lm_head.weight and copies the
embedding into its lm_head instead.
"""

import json
from types import SimpleNamespace

import torch

from torchtitan.experiments.transformers_modeling_backend.state_dict_adapter import (
    HFTransformerStateDictAdapter,
)

_TITAN_STATE = {
    "model.model.embed_tokens.weight": torch.ones(4, 2),
    "model.lm_head.weight": torch.zeros(4, 2),
}


def _adapter(tmp_path, *, checkpoint_ties: bool | None, model_ties: bool):
    if checkpoint_ties is not None:
        (tmp_path / "config.json").write_text(
            json.dumps({"tie_word_embeddings": checkpoint_ties})
        )
    return HFTransformerStateDictAdapter(
        SimpleNamespace(tie_word_embeddings=model_ties), str(tmp_path)
    )


def test_untied_model_loads_a_tied_checkpoint(tmp_path) -> None:
    adapter = _adapter(tmp_path, checkpoint_ties=True, model_ties=False)
    assert "lm_head.weight" not in adapter.to_hf(dict(_TITAN_STATE))
    loaded = adapter.from_hf({"model.embed_tokens.weight": torch.ones(4, 2)})
    torch.testing.assert_close(loaded["model.lm_head.weight"], torch.ones(4, 2))


def test_untied_checkpoint_keeps_its_lm_head(tmp_path) -> None:
    adapter = _adapter(tmp_path, checkpoint_ties=False, model_ties=True)
    assert "lm_head.weight" in adapter.to_hf(dict(_TITAN_STATE))


def test_without_config_json_the_model_config_decides(tmp_path) -> None:
    adapter = _adapter(tmp_path, checkpoint_ties=None, model_ties=True)
    assert "lm_head.weight" not in adapter.to_hf(dict(_TITAN_STATE))
