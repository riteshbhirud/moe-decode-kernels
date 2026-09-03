from __future__ import annotations

import pytest
import torch

from conftest import DEVICE, needs_triton
from moe_decode_kernels.ref.moe_ref import make_problem

pytestmark = needs_triton


def expected_meta(ids: torch.Tensor, E: int, tp: int):
    flat = ids.reshape(-1).tolist()
    max_slots = min(E, len(flat))
    active, pairs = [], []
    for e in range(E):
        ps = [p for p, v in enumerate(flat) if v == e]
        if ps:
            active.append(e)
            pairs.append((ps + [-1] * tp)[:tp])
    nact = len(active)
    active += [-1] * (max_slots - nact)
    pairs += [[-1] * tp] * (max_slots - nact)
    return nact, active, [p for row in pairs for p in row]


@pytest.mark.parametrize("routing", ["random", "shared", "disjoint", "skewed", "hot_tail"])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 8, 16, 17, 32])
@pytest.mark.parametrize("E,k", [(8, 2), (64, 6), (128, 8), (100, 3)])
def test_route_metadata_exact(routing, M, E, k):
    from moe_decode_kernels.kernels.moe_triton import route
    _, _, _, ids, _ = make_problem(E, 16, 128, k, M, routing=routing, seed=E + M)
    ids = ids.to(DEVICE)
    active, pairs, nact, tp = route(ids, E, M, k)
    n, a, p = expected_meta(ids.cpu(), E, tp)
    assert int(nact.item()) == n
    assert active.cpu().tolist() == a
    assert pairs.cpu().tolist() == p


def test_route_ignores_invalid_ids():
    from moe_decode_kernels.kernels.moe_triton import route
    ids = torch.tensor([[3, -1], [7, 3], [9, 0]], dtype=torch.int32, device=DEVICE)
    active, pairs, nact, tp = route(ids, 8, 3, 2)
    n, a, p = expected_meta(ids.cpu(), 8, tp)
    assert int(nact.item()) == n == 3
    assert active.cpu().tolist() == a
    assert pairs.cpu().tolist() == p
