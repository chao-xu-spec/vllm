# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's fused-EP expert rebalancer (`ergo_fused_ep_rebalance`) on a CPU: the
placement plan, and the move itself between gloo ranks. The serving path is in
`test_amd_moe.py::test_fused_ep_prefill_matches_staged`."""

import multiprocessing
import socket

import numpy as np
import torch
import torch.distributed as dist

from vllm.models.ergo.amd.ops import expert_rebalance as R

WORLD, EPR, LAYERS, HIDDEN = 4, 4, 2, 6
EXPERTS = WORLD * EPR


def _routes(seed: int, samples: int = 16) -> torch.Tensor:
    """Skewed routes per sample, layer and expert, `[S, L, E]`."""
    g = torch.Generator().manual_seed(seed)
    popularity = torch.rand(LAYERS, EXPERTS, generator=g) ** 4 * 400 + 5
    return torch.poisson(popularity.expand(samples, -1, -1), generator=g).int()


def test_plan_balances_the_ranks():
    """The plan keeps `EPR` experts a rank and lowers the busiest rank's
    routes; a layer below the gain bar keeps its placement."""
    counts = _routes(0).numpy()
    plan, costs = R.plan_placement(counts, EPR, 400, True, 0.02, 0)
    stay = np.arange(EXPERTS) // EPR
    for ranks, (before, after) in zip(plan, costs):
        assert np.bincount(ranks, minlength=WORLD).tolist() == [EPR] * WORLD
        assert after < 0.9 * before and (ranks != stay).any()
    plan, costs = R.plan_placement(counts, EPR, 400, True, 0.99, 0)
    assert (plan == stay).all() and all(a == b for b, a in costs)


def test_transfer_cycles_visit_a_rank_once():
    moves = [(0, 1, 0), (0, 2, 1), (1, 0, 4), (2, 3, 8), (3, 0, 12), (1, 2, 5)]
    moves += [(2, 1, 9)]
    cycles = R.transfer_cycles(moves, WORLD)
    assert sorted(sum(cycles, [])) == sorted(moves)
    for cycle in cycles:
        assert sorted(m[0] for m in cycle) == sorted(m[1] for m in cycle)
        assert len({m[0] for m in cycle}) == len(cycle)


def _expert_rows(layer: int, experts: range, width: int, dtype) -> torch.Tensor:
    """A tensor's rows of `experts`: every element names its layer and expert."""
    ids = torch.tensor(experts).view(-1, 1).expand(-1, width)
    return (ids + 100 * layer).to(dtype).contiguous()


def _rank(rank: int, port: int) -> None:
    """One EP rank: fused-EP steps with skewed routes until the rebalancer has
    moved experts twice, checking every layer's tensors after each move."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    rebalancer = R.ExpertRebalancer(None, rank, WORLD, EPR)
    own, everyone = range(rank * EPR, (rank + 1) * EPR), range(EXPERTS)
    layers = []
    for i in range(LAYERS):
        local = [
            _expert_rows(i, own, 40, torch.uint8),  # packed weights
            _expert_rows(i, own, 7, torch.uint8),  # block scales
            _expert_rows(i, own, HIDDEN, torch.float32),  # output-norm scales
        ]
        gate = _expert_rows(i, everyone, HIDDEN, torch.bfloat16)
        table = _expert_rows(i, everyone, HIDDEN, torch.float32)
        copy = gate.clone()
        layer = rebalancer.add_layer(
            local, [gate, table], lambda gate=gate, copy=copy: copy.copy_(gate)
        )
        layers.append((layer, local, gate, table, copy))
    g = torch.Generator().manual_seed(rank)
    placements = [torch.arange(EXPERTS).repeat(LAYERS, 1)]
    for _ in range(4000):
        if len(placements) == 3:
            break
        layers[0][0].begin()
        if rebalancer.rebalances == len(placements):
            placement = torch.stack([gate[:, 0].long() for _, _, gate, _, _ in layers])
            placement -= 100 * torch.arange(LAYERS).view(-1, 1)
            # Every id holds one expert in all its tensors, on the id's rank.
            assert placement.sort(dim=1).values.eq(placements[0]).all()
            assert not placement.eq(placements[-1]).all(dim=1).any(), "nothing moved"
            for i, (_, local, gate, table, copy) in enumerate(layers):
                held = placement[i, list(own), None] + 100 * i
                assert all(t.eq(held).all() for t in local)
                assert table[:, 0].eq(gate[:, 0].float()).all()
                assert torch.equal(table[list(own)], local[2])
                assert torch.equal(copy, gate)
            placements.append(placement)
        # The routes follow the ids, with another skew after every rebalance.
        popularity = _routes(len(placements), samples=1)[0].float()
        for i, (layer, *_) in enumerate(layers):
            layer.record(torch.multinomial(popularity[i], 64, True, generator=g))
    assert len(placements) == 3
    dist.destroy_process_group()


def test_rebalance_moves_experts_between_ranks():
    """Two scheduled rebalances over gloo ranks: every expert's weights,
    scales, gate row and norm-table row stay together under one id, the rank
    owning the id holds the weights, and the derived gate copy is refreshed."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    ranks = [ctx.Process(target=_rank, args=(r, port)) for r in range(WORLD)]
    for p in ranks:
        p.start()
    for p in ranks:
        p.join(timeout=300)
    assert [p.exitcode for p in ranks] == [0] * WORLD
