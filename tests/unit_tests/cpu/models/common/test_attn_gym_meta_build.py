# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A meta-device build skips the Attention Gym backend check (PanocularAI fork)."""

import pytest
import torch

from torchtitan.models.common.attn_gym import _MissingKernel, require_attn_gym


def test_meta_device_build_skips_the_backend_check() -> None:
    with torch.device("meta"):
        require_attn_gym(_MissingKernel)


def test_a_real_build_still_fails_on_a_missing_backend() -> None:
    with pytest.raises(ModuleNotFoundError):
        require_attn_gym(_MissingKernel)
