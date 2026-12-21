# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.data.token_files import (
    rank_positions,
    token_row,
    TokenFileDataLoader,
    TokenFiles,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer

_TOKENIZER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "tokenizer"
)


def _write(root: Path, tokens, *, shard_tokens=1000, bos=None, eos=None) -> Path:
    """Token files as the tokenize job writes them."""
    root.mkdir(parents=True, exist_ok=True)
    tokens = np.asarray(tokens, dtype="<u4")
    shards = []
    for i, at in enumerate(range(0, len(tokens), shard_tokens)):
        part = tokens[at : at + shard_tokens]
        (root / f"tokens-{i:05d}.bin").write_bytes(part.tobytes())
        shards.append({"path": f"tokens-{i:05d}.bin", "tokens": len(part)})
    index = {"format": 1, "dtype": "uint32", "byteorder": "little"}
    index |= {"shards": shards, "bos_id": bos, "eos_id": eos}
    (root / "index.json").write_text(json.dumps(index))
    return root


def _loader(path, *, context=4, per_microbatch=2, **config) -> TokenFileDataLoader:
    config = {"num_prefetch_microbatches": 0} | config
    return TokenFileDataLoader.Config(path=str(path), **config).build(
        dp_world_size=99,  # ignored: seek() places the loader
        dp_rank=7,
        tokenizer=None,
        max_context_length=context,
        num_tokens_per_microbatch=context * per_microbatch,
    )


def _samples(microbatch, context=4) -> list[int]:
    """Sample ids of a microbatch from a stream whose token i is i."""
    return [int(t) // context for t in microbatch.input.reshape(-1)[::context]]


def _read(loader, step, steps, *, per_step, dp_rank, dp_size) -> list[int]:
    out = []
    for s in range(step, step + steps):
        loader.seek(s, microbatches_per_step=per_step, dp_rank=dp_rank, dp_size=dp_size)
        for _ in range(per_step):
            out += _samples(next(loader))
    return out


# The phase test: islands of different sizes, one resized, read every sample of
# each step's block exactly once.


def _island_positions(steps, *, step_samples, offset, island_samples, dp_size):
    return [
        p
        for s in steps
        for rank in range(dp_size)
        for p in rank_positions(
            s,
            step_samples=step_samples,
            offset=offset,
            island_samples=island_samples,
            dp_rank=rank,
            dp_size=dp_size,
        )
    ]


def test_two_islands_of_different_sizes_resized_read_each_position_once():
    a = dict(step_samples=12, offset=0, island_samples=4)
    b = dict(step_samples=12, offset=4, island_samples=8)
    read = _island_positions(range(100), dp_size=4, **a)
    read += _island_positions(range(100), dp_size=8, **b)
    # b resumes on 2 GPUs: same samples per step, more per rank.
    read += _island_positions(range(100, 200), dp_size=4, **a)
    read += _island_positions(range(100, 200), dp_size=2, **b)
    assert sorted(read) == list(range(200 * 12))


def test_islands_at_different_speeds_never_overlap():
    a = _island_positions(
        range(150), step_samples=12, offset=0, island_samples=4, dp_size=4
    )
    b = _island_positions(
        range(90), step_samples=12, offset=4, island_samples=8, dp_size=8
    )
    assert not set(a) & set(b)
    assert len(set(a)) == len(a) and len(set(b)) == len(b)


@pytest.mark.parametrize(
    "kw",
    [
        dict(offset=8, island_samples=8),  # runs past the block
        dict(offset=0, island_samples=6),  # 6 over 4 ranks
    ],
)
def test_a_slice_that_does_not_fit_is_refused(kw):
    with pytest.raises(ValueError):
        rank_positions(0, step_samples=12, dp_rank=0, dp_size=4, **kw)


# The loader at those positions.


def test_the_loader_reads_the_samples_its_positions_name(tmp_path):
    path = _write(tmp_path, range(10_001))
    loader = _loader(path, step_samples=12, offset=4)
    order = loader._order
    got = _read(loader, 3, 2, per_step=2, dp_rank=1, dp_size=2)
    want = [
        int(order[p])
        for s in (3, 4)
        for p in rank_positions(
            s, step_samples=12, offset=4, island_samples=8, dp_rank=1, dp_size=2
        )
    ]
    assert got == want
    loader.close()


def test_resized_islands_read_each_sample_of_a_block_once(tmp_path):
    path = _write(tmp_path, range(10_001))
    a = [_loader(path, step_samples=12, offset=0) for _ in range(2)]
    b = [_loader(path, step_samples=12, offset=4) for _ in range(4)]
    read = []
    for r, ld in enumerate(a):  # 2 GPUs x 1 microbatch x 2 samples = 4 a step
        read += _read(ld, 0, 10, per_step=1, dp_rank=r, dp_size=2)
    for r, ld in enumerate(b):  # 4 x 1 x 2 = 8
        read += _read(ld, 0, 10, per_step=1, dp_rank=r, dp_size=4)
    for r, ld in enumerate(a):
        read += _read(ld, 10, 10, per_step=1, dp_rank=r, dp_size=2)
    for r, ld in enumerate(b[:2]):  # resized to 2 GPUs x 2 microbatches x 2 = 8
        read += _read(ld, 10, 10, per_step=2, dp_rank=r, dp_size=2)
    order = a[0]._order
    assert sorted(read) == sorted(int(order[p]) for p in range(20 * 12))
    for ld in a + b:
        ld.close()


def test_a_slice_of_another_size_than_the_island_reads_is_refused(tmp_path):
    path = _write(tmp_path, range(10_001))
    loader = _loader(path, step_samples=12, offset=4, island_samples=8)
    loader.seek(0, microbatches_per_step=2, dp_rank=0, dp_size=2)  # 2 x 2 x 2 = 8
    with pytest.raises(ValueError, match="reads 4 samples per step.*holds 8"):
        loader.seek(0, microbatches_per_step=1, dp_rank=0, dp_size=2)
    loader.close()


def test_a_jump_in_step_rereads_from_there(tmp_path):
    """A replica that heals from a peer takes the peer's step mid-run."""
    path = _write(tmp_path, range(10_001))
    healed = _loader(path, num_prefetch_microbatches=2)
    _read(healed, 0, 3, per_step=2, dp_rank=0, dp_size=1)
    fresh = _loader(path)
    assert _read(healed, 7, 2, per_step=2, dp_rank=0, dp_size=1) == _read(
        fresh, 7, 2, per_step=2, dp_rank=0, dp_size=1
    )
    # A seek mid-step restarts the step.
    healed.seek(9, microbatches_per_step=2, dp_rank=0, dp_size=1)
    next(healed)
    assert _read(healed, 9, 1, per_step=2, dp_rank=0, dp_size=1) == _read(
        fresh, 9, 1, per_step=2, dp_rank=0, dp_size=1
    )
    healed.close()
    fresh.close()


def test_an_epoch_reshuffles_and_covers_every_sample(tmp_path):
    path = _write(tmp_path, range(41))  # 10 samples of 4
    loader = _loader(path, per_microbatch=1)
    first = _read(loader, 0, 10, per_step=1, dp_rank=0, dp_size=1)
    second = _read(loader, 10, 10, per_step=1, dp_rank=0, dp_size=1)
    assert sorted(first) == sorted(second) == list(range(10))
    assert first != second
    loader.close()


def test_the_loader_saves_no_position(tmp_path):
    loader = _loader(_write(tmp_path, range(101)))
    assert loader.state_dict() == {}
    loader.load_state_dict({})
    with pytest.raises(RuntimeError, match="seek"):
        next(loader)


def test_reads_cross_shard_ends(tmp_path):
    files = TokenFiles(_write(tmp_path, range(25), shard_tokens=10))
    assert files.read(8, 15).tolist() == list(range(8, 23))


def test_shards_that_disagree_with_the_index_are_refused(tmp_path):
    path = _write(tmp_path, range(20))
    index = json.loads((path / "index.json").read_text())
    (path / "index.json").write_text(json.dumps(index | {"format": 2}))
    with pytest.raises(ValueError, match="format 2"):
        TokenFiles(path)
    index["shards"][0]["tokens"] += 1
    (path / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="holds 20 tokens"):
        TokenFiles(path)


# Rows: what training on the raw text would see.

BOS, EOS = 1, 2


def test_a_row_never_predicts_across_documents(tmp_path):
    # documents [1 5 6 2] [1 7 2] [1 8 9 10 2], then 11 12 (a document's start)
    stream = [1, 5, 6, 2, 1, 7, 2, 1, 8, 9, 10, 2, 11, 12]
    files = TokenFiles(_write(tmp_path, stream, bos=BOS, eos=EOS))
    row = token_row(files, [0, 1, 2], max_context_length=4, max_num_documents=None)
    assert row.input_ids.tolist() == [1, 5, 6, 2, 1, 7, 2, 1, 8, 9, 10, 2]
    i = IGNORE_INDEX
    assert row.labels.tolist() == [5, 6, 2, i, 7, 2, i, 8, 9, 10, 2, i]
    # Positions restart at each document and each sample.
    assert row.positions.tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 0, 1, 2, 3]


def test_one_token_for_bos_and_eos_trains_what_raw_text_does(tmp_path):
    # GPT-2 style: <|endoftext|> (2) both ends and starts. Documents [2 5 6 2] [2 7 2].
    E = 2
    files = TokenFiles(_write(tmp_path, [E, 5, 6, E, E, 7, E, E, 8], bos=E, eos=E))
    row = token_row(files, [0, 1], max_context_length=4, max_num_documents=None)
    assert row.input_ids.tolist() == [E, 5, 6, E, E, 7, E, E]
    i = IGNORE_INDEX
    # raw text trains E->5 (the first token) and 6->E (the EOS); only E->E crosses
    assert row.labels.tolist() == [5, 6, E, i, 7, E, i, 8]
    assert row.positions.tolist() == [0, 1, 2, 3, 0, 1, 2, 0]


def test_without_eos_a_bos_starts_each_document(tmp_path):
    files = TokenFiles(_write(tmp_path, [1, 5, 6, 1, 7], bos=BOS))
    row = token_row(files, [0], max_context_length=4, max_num_documents=None)
    assert row.labels.tolist() == [5, 6, IGNORE_INDEX, 7]
    assert row.positions.tolist() == [0, 1, 2, 0]


def test_documents_past_the_cap_join_the_one_before(tmp_path):
    stream = [1, 2, 1, 2, 1, 2, 1, 2, 1]
    files = TokenFiles(_write(tmp_path, stream, bos=BOS, eos=EOS))
    row = token_row(files, [0, 1], max_context_length=4, max_num_documents=3)
    # 2 sample starts + 1 document start fit; the last document joins its sample's.
    assert row.positions.tolist() == [0, 1, 0, 1, 0, 1, 2, 3]
    with pytest.raises(ValueError, match="below the 2 samples"):
        token_row(files, [0, 1], max_context_length=4, max_num_documents=1)


def test_token_files_train_on_what_packed_raw_text_does(tmp_path):
    """The (input, label) pairs trained on, in order, match the raw-text path."""
    tokenizer = HuggingFaceTokenizer(tokenizer_path=_TOKENIZER_PATH)
    source = DATASETS["c4_test"].source.build()
    stream = []
    for i in range(200):
        stream += tokenizer.encode(source[i]["text"], add_bos=True, add_eos=True)
    path = _write(
        tmp_path,
        stream,
        shard_tokens=10_000,
        bos=tokenizer.bos_id,
        eos=tokenizer.eos_id,
    )

    def pairs(microbatches) -> list[tuple[int, int]]:
        out = []
        for mb in microbatches:
            keep = mb.labels != IGNORE_INDEX
            out += list(zip(mb.input[keep].tolist(), mb.labels[keep].tolist()))
        return out

    raw = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        shuffle=False,
        num_prefetch_microbatches=0,
    ).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        max_context_length=256,
        num_tokens_per_microbatch=256,
    )
    files = _loader(path, context=256, per_microbatch=1, shuffle=False)
    files.seek(0, microbatches_per_step=1, dp_rank=0, dp_size=1)
    raw_iter = iter(raw)
    want = pairs(next(raw_iter) for _ in range(60))
    got = pairs(next(files) for _ in range(60))
    n = min(len(want), len(got))
    assert n > 10_000
    assert got[:n] == want[:n]
    mb = next(files)
    steps = mb.positions[1:] - mb.positions[:-1]
    assert bool(torch.all((steps == 1) | (mb.positions[1:] == 0)))
    raw.close()
    files.close()
