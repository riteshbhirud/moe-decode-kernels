from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
R = pytest.importorskip("real_data")


def test_steps_take_one_token_from_each_of_m_documents():
    owner = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4])
    seqs, pos = R.step_index(owner, 64, 4, 50, seed=1)
    assert seqs.shape == pos.shape == (50, 4)
    assert all(owner[s].unique().numel() == 4 for s in seqs)
    assert pos.min() >= R.FIRST_POS and pos.max() < 64
    again, _ = R.step_index(owner, 64, 4, 50, seed=1)
    other, _ = R.step_index(owner, 64, 4, 50, seed=2)
    assert torch.equal(seqs, again) and not torch.equal(seqs, other)


def test_random_routing_gives_distinct_experts_per_token():
    for ids in R.random_ids(4, 10, 64, 6, seed=0):
        assert ids.shape == (4, 6) and ids.dtype == torch.int32
        assert all(r.unique().numel() == 6 for r in ids)
        assert ids.min() >= 0 and ids.max() < 64


def test_tuning_and_evaluation_text_come_from_different_files():
    assert R.SPLITS["tune"] != R.SPLITS["eval"]
