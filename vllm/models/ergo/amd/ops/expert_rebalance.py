# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic expert load balancing for Ergo's `moe_fused_ep` route
(`kernel_config.amd_kernels.ergo_fused_ep_rebalance`).

Fused EP runs every route on the rank that holds its expert, so a prefill step
takes as long as its busiest rank. The rebalancer moves experts between the EP
ranks until the ranks work about the same number of routes. It plans from the
routes of the server's own traffic only; nothing is read from disk.

Rank `r` always holds the expert ids `[r * epr, (r + 1) * epr)`, which the
fused-EP kernel, the other `amd_kernels` MoE routes and the monokernel rely on.
A rebalance therefore renumbers a layer's experts: id `j` takes the expert that
had id `perm[j]`. Every tensor is rewritten in place, so kernels and captured
CUDA graphs keep their pointers and nothing is recaptured:

- the routed experts' weights, their block scales and their output-norm scales
  move between ranks as point-to-point byte copies on the EP device group, one
  packed message a peer and round;
- the gate rows, the router bias, the route's all-rank norm table and the
  `moe_router` route's gate copy are permuted on every rank.

A token keeps its experts and their weights; only the rank running a route and
the order a token's routes are summed in change, so outputs match to rounding.

Every `SAMPLE_EVERY`-th fused-EP step each rank adds its shard's routes per
expert to a ring of `WINDOW` samples. After `FIRST_CHECK` samples, then every
`CHECK_EVERY` (doubling, up to 8x, while a check moves nothing), the ranks sum
their rings and rank 0 plans the placement with the smallest mean over the
samples of the busiest rank's routes. Layers that gain at least `MIN_GAIN`
(`MIN_GAIN_LATER` after the first rebalance, so that sampling noise does not
shuffle experts) are moved. A check is collective and blocks its step: every
rank runs the same fused-EP steps, so all reach it together. Steps captured
into a CUDA graph are not counted. Per-id fingerprints of the expert tensors,
taken before and after a layer's move, must agree with the plan.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

logger = init_logger(__name__)

SAMPLE_EVERY = 4
WINDOW = 128
FIRST_CHECK = 48
CHECK_EVERY = 256
MIN_GAIN = 0.02
MIN_GAIN_LATER = 0.05
# Fused-EP steps before the first sample (warm-up and profiling steps).
SKIP_STEPS = 4
SEARCH_ITERS = 1200
# Transfer cycles a round: bounds the packed send and receive buffers.
CYCLES_PER_ROUND = 4
_FINGERPRINT_CHUNK = 1 << 20

Move = tuple[int, int, int]  # (source rank, destination rank, expert id)


def transfer_cycles(moves: list[Move], world: int) -> list[list[Move]]:
    """Splits `moves`, in which every rank sends as many experts as it
    receives, into cycles that visit a rank at most once."""
    out: list[list[Move]] = [[] for _ in range(world)]
    for m in sorted(moves, key=lambda m: (m[0], m[2]), reverse=True):
        out[m[0]].append(m)
    cycles = []
    left = len(moves)
    while left:
        path: list[Move] = []
        rank = next(r for r in range(world) if out[r])
        pos = {rank: 0}
        while True:
            m = out[rank].pop()
            path.append(m)
            rank = m[1]
            if rank in pos:
                break
            pos[rank] = len(path)
        # The walk into the cycle goes back.
        for m in reversed(path[: pos[rank]]):
            out[m[0]].append(m)
        cycles.append(path[pos[rank] :])
        left -= len(cycles[-1])
    return cycles


def plan_placement(
    counts: np.ndarray, epr: int, iters: int, first: bool, min_gain: float, seed: int
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Plans the rank of every expert from sampled routes.

    Args:
        counts: Routes per sample, layer and current expert id, `[S, L, E]`.
        epr: Experts a rank.
        iters: Swap attempts of the local search per start.
        first: Also start from a greedy placement by mean routes.
        min_gain: Relative cost drop below which a layer keeps its placement.
        seed: Seed of the local search.

    Returns:
        The target rank of every current expert id, `[L, E]`, with `epr` ids a
        rank, and each layer's cost before and after: the mean over the
        samples of the busiest rank's routes over the mean rank's.

    """
    num_layers, num_experts = counts.shape[1:]
    world = num_experts // epr
    current = np.arange(num_experts) // epr
    plan = np.tile(current.astype(np.int32), (num_layers, 1))
    costs = []
    for layer in range(num_layers):
        c = counts[:, layer].astype(np.int64)
        c = c[c.sum(axis=1) > 0]
        if c.shape[0] < 4:
            costs.append((1.0, 1.0))
            continue
        weight = 1.0 / np.maximum(c.sum(axis=1) / world, 1.0)

        def loads(ranks: np.ndarray, c=c) -> np.ndarray:
            return np.stack([c[:, ranks == r].sum(axis=1) for r in range(world)], 1)

        before = float((loads(current).max(axis=1) * weight).mean())
        rng = np.random.default_rng(seed + layer)
        starts = [current.copy()]
        if first:
            mean = c.mean(axis=0)
            greedy = np.full(num_experts, -1)
            held, load = np.zeros(world, dtype=np.int64), np.zeros(world)
            for e in np.argsort(-mean, kind="stable"):
                free = [r for r in range(world) if held[r] < epr]
                r = min(free, key=lambda r: (load[r], r))
                greedy[e] = r
                held[r] += 1
                load[r] += mean[e]
            starts.append(greedy)
        best, best_cost = current, before
        for ranks in starts:
            load = loads(ranks).astype(np.float64)
            cost = float((load.max(axis=1) * weight).sum())
            for _ in range(iters):
                # Swap an expert of the most often busiest rank with another.
                busy = int(np.bincount(load.argmax(axis=1), minlength=world).argmax())
                e1 = int(rng.choice(np.flatnonzero(ranks == busy)))
                e2 = int(rng.integers(num_experts))
                other = int(ranks[e2])
                if other == busy:
                    continue
                delta = c[:, e1] - c[:, e2]
                load[:, busy] -= delta
                load[:, other] += delta
                new = float((load.max(axis=1) * weight).sum())
                if new < cost:
                    cost = new
                    ranks[e1], ranks[e2] = other, busy
                else:
                    load[:, busy] += delta
                    load[:, other] -= delta
            cost /= c.shape[0]
            if cost < best_cost:
                best, best_cost = ranks, cost
        if best_cost <= before * (1.0 - min_gain):
            plan[layer] = best
            costs.append((before, best_cost))
        else:
            costs.append((before, before))
    return plan, costs


def _refresh(routing: Any, gate: torch.Tensor, bias: torch.Tensor) -> None:
    """The `moe_router` route's copy of the gate after a move."""
    routing.weight.copy_(routing.pkg.shuffle_weight(gate))
    if routing.bias.data_ptr() != bias.data_ptr():
        routing.bias.copy_(bias)


@dataclass(eq=False)
class RebalancedLayer:
    rebalancer: "ExpertRebalancer"
    # This rank's per-expert tensors, expert-major, as `[epr, bytes]` views.
    local: list[torch.Tensor]
    # Tensors with a row per expert of every rank.
    world: list[torch.Tensor]
    # Rebuilds what derives from `world` after a move.
    refresh: Callable[[], None] | None
    # Routes per sample and expert id.
    counts: torch.Tensor

    def _eager(self) -> bool:
        # A step captured into a CUDA graph is neither counted nor sampled.
        return not (self.counts.is_cuda and torch.cuda.is_current_stream_capturing())

    def begin(self) -> None:
        """Called before the layer's routing in a fused-EP step."""
        if self.rebalancer.layers[0] is self and self._eager():
            self.rebalancer.begin_step()

    def record(self, topk_ids: torch.Tensor) -> None:
        """Adds a sampled step's routes to the ring."""
        if self.rebalancer.sampling and self._eager():
            ids = topk_ids.reshape(-1).long()
            self.counts[self.rebalancer.samples % WINDOW].index_add_(
                0, ids, torch.ones_like(ids, dtype=torch.int32)
            )


class ExpertRebalancer:
    """One per worker process: the layers' route samples and their moves."""

    _instance: "ExpertRebalancer | None" = None

    def __init__(
        self, group: dist.ProcessGroup | None, rank: int, world: int, epr: int
    ) -> None:
        self.group, self.rank, self.world, self.epr = group, rank, world, epr
        self.num_experts = world * epr
        self.layers: list[RebalancedLayer] = []
        self.step = self.samples = self.rebalances = 0
        self.sampling = False
        self.next_check, self.check_every = FIRST_CHECK, CHECK_EVERY
        self.send: torch.Tensor | None = None
        self.recv: torch.Tensor | None = None

    @classmethod
    def add_moe(cls, moe: Any) -> RebalancedLayer | None:
        """Registers an Ergo MoE layer that runs the `moe_fused_ep` route; None
        when its experts cannot be rebalanced."""
        ep = get_ep_group()
        epr = moe.n_local_physical_experts
        routed = moe.experts.routed_experts
        quant_config = routed.quant_method.moe_kernel.fused_experts.quant_config
        local = [
            getattr(t, "data", t)
            for t in (
                routed.w13_weight,
                quant_config.w1_scale,
                routed.w2_weight,
                quant_config.w2_scale,
                routed.expert_output_norm_scale,
            )
        ]
        table = moe.akr_fused_ep.norm_scale
        if moe.n_logical_experts != epr * ep.world_size:
            reason = f"{moe.n_logical_experts} experts on {ep.world_size} ranks"
        elif (dist.get_rank(), dist.get_world_size()) != (
            ep.rank_in_group,
            ep.world_size,
        ):
            # Point-to-point peers are ranks of the whole process group.
            reason = "the EP group is not the whole torch.distributed group"
        elif not all(t.is_contiguous() and t.numel() % epr == 0 for t in local):
            reason = "the expert tensors are not contiguous and expert-major"
        elif getattr(moe.gate, "_bf16x3_weight", None) is not None:
            reason = "the gate keeps a derived weight split"
        elif table.shape != (moe.n_logical_experts, moe.hidden_size):
            reason = "unexpected all-rank norm table"
        else:
            reason = None
        if reason is not None:
            logger.warning_once("Ergo ergo_fused_ep_rebalance: OFF (%s)", reason)
            return None
        if cls._instance is None:
            cls._instance = cls(ep.device_group, ep.rank_in_group, ep.world_size, epr)
            logger.info(
                "Ergo ergo_fused_ep_rebalance: ON (rank %d of %d)",
                ep.rank_in_group,
                ep.world_size,
            )
        gate, bias = moe.gate.weight.data, moe.router_bias.data
        routing = None if moe.akr_experts is None else moe.akr_experts.routing
        refresh = None if routing is None else partial(_refresh, routing, gate, bias)
        return cls._instance.add_layer(local, [gate, bias, table], refresh)

    def add_layer(
        self,
        local: list[torch.Tensor],
        world: list[torch.Tensor],
        refresh: Callable[[], None] | None = None,
    ) -> RebalancedLayer:
        """Adds a layer by its tensors; the last of `local` and of `world` are
        the output-norm scales of this rank's and of every rank's experts."""
        local = [t.view(torch.uint8).reshape(self.epr, -1) for t in local]
        device = local[0].device
        if self.send is None:
            # Allocated at load, so the KV cache is sized with them in place.
            nbytes = CYCLES_PER_ROUND * sum(t.shape[1] for t in local)
            self.send = torch.empty(nbytes, dtype=torch.uint8, device=device)
            self.recv = torch.empty_like(self.send)
        counts = torch.zeros(WINDOW, self.num_experts, dtype=torch.int32, device=device)
        self.layers.append(RebalancedLayer(self, local, world, refresh, counts))
        return self.layers[-1]

    def begin_step(self) -> None:
        """Counts a fused-EP step before its first layer's routing and, when a
        check is due, rebalances every layer."""
        self.samples += self.sampling
        self.step += 1
        if self.samples >= self.next_check:
            # The plan is made on the host and the moves are verified there.
            with gpu_sync_allowed():
                moved = self.rebalance(MIN_GAIN_LATER if self.rebalances else MIN_GAIN)
            self.check_every = (
                CHECK_EVERY if moved else min(2 * self.check_every, 8 * CHECK_EVERY)
            )
            self.next_check = self.samples + self.check_every
        self.sampling = self.step > SKIP_STEPS and self.step % SAMPLE_EVERY == 0
        if self.sampling:
            for layer in self.layers:
                layer.counts[self.samples % WINDOW].zero_()

    def rebalance(self, min_gain: float) -> int:
        """Collective over the EP ranks: plans from the sampled routes and
        moves the experts. Returns the number of experts moved."""
        start = time.perf_counter()
        num_samples = min(self.samples, WINDOW)
        counts = torch.stack([la.counts[:num_samples] for la in self.layers], dim=1)
        dist.all_reduce(counts, group=self.group)
        plan = torch.zeros_like(counts[0])
        costs = None
        if self.rank == 0:
            first = self.rebalances == 0
            planned, costs = plan_placement(
                counts.cpu().numpy(),
                self.epr,
                SEARCH_ITERS if first else max(1, SEARCH_ITERS // 3),
                first,
                min_gain,
                1000 * self.rebalances,
            )
            plan.copy_(torch.from_numpy(planned))
        # Rank 0's plan to every rank: the others hold zeros.
        dist.all_reduce(plan, group=self.group)
        moved = 0
        for layer, ranks in zip(self.layers, plan.tolist()):
            moves = [
                (e // self.epr, r, e) for e, r in enumerate(ranks) if r != e // self.epr
            ]
            if moves:
                if any(ranks.count(r) != self.epr for r in range(self.world)):
                    raise RuntimeError("Ergo expert rebalance: unbalanced plan")
                self._move(layer, moves)
                moved += len(moves)
        self.rebalances += 1
        if costs is not None:
            before, after = np.mean(costs, axis=0)
            logger.info(
                "Ergo expert rebalance %d at fused-EP step %d (%d samples): "
                "busiest/mean rank routes %.3f -> %.3f, %d experts moved in %.1f s",
                self.rebalances,
                self.step,
                num_samples,
                before,
                after,
                moved,
                time.perf_counter() - start,
            )
        return moved

    def _fingerprint(self, layer: RebalancedLayer) -> torch.Tensor:
        """A fingerprint of every expert id's tensors over the ranks, `[E]`."""
        own = torch.zeros(self.epr, dtype=torch.int64, device=layer.counts.device)
        for i, t in enumerate(layer.local, 1):
            if t.shape[1] % 4 == 0 and t.storage_offset() % 4 == 0:
                t = t.view(torch.int32)
            # Summed in pieces: a sum casts its whole input to int64 first.
            for start in range(0, t.shape[1], _FINGERPRINT_CHUNK):
                piece = t[:, start : start + _FINGERPRINT_CHUNK]
                own += piece.sum(dim=1, dtype=torch.int64) * i
            # A strided sample with another weight, so that pieces swapped
            # between two tensors of an expert show too.
            own += t[:, ::4099].sum(dim=1, dtype=torch.int64) * (131 * i)
        fingerprint = own.new_zeros(self.num_experts)
        fingerprint[self.rank * self.epr :][: self.epr] = own
        dist.all_reduce(fingerprint, group=self.group)
        return fingerprint

    def _move(self, layer: RebalancedLayer, moves: list[Move]) -> None:
        epr, me = self.epr, self.rank
        assert self.send is not None and self.recv is not None
        before = self._fingerprint(layer)
        perm = list(range(self.num_experts))  # new id j <- old id perm[j]
        cycles = transfer_cycles(moves, self.world)
        for start in range(0, len(cycles), CYCLES_PER_ROUND):
            round_moves = sum(cycles[start : start + CYCLES_PER_ROUND], [])
            # The ids a rank gives up, ascending, take what it receives ordered
            # by (source rank, id).
            new_id = {}
            for r in range(self.world):
                freed = sorted(m[2] for m in round_moves if m[0] == r)
                incoming = sorted(m for m in round_moves if m[1] == r)
                for e, m in zip(freed, incoming):
                    new_id[m] = e
                    perm[e] = m[2]
            outgoing = sorted(
                (m for m in round_moves if m[0] == me), key=lambda m: m[1:]
            )
            incoming = sorted(m for m in round_moves if m[1] == me)
            if not outgoing:
                continue
            ops = []
            offset = 0
            for peer in sorted({m[1] for m in outgoing}):
                start_offset = offset
                for m in outgoing:
                    if m[1] == peer:
                        for t in layer.local:
                            row = t[m[2] % epr]
                            self.send[offset : offset + row.numel()].copy_(row)
                            offset += row.numel()
                buf = self.send[start_offset:offset]
                ops.append(dist.P2POp(dist.isend, buf, peer, self.group))
            expert_bytes = offset // len(outgoing)
            offset = 0
            for peer in sorted({m[0] for m in incoming}):
                nbytes = expert_bytes * sum(m[0] == peer for m in incoming)
                buf = self.recv[offset : offset + nbytes]
                ops.append(dist.P2POp(dist.irecv, buf, peer, self.group))
                offset += nbytes
            for request in dist.batch_isend_irecv(ops):
                request.wait()
            offset = 0
            for m in incoming:  # ordered by (source rank, id), as packed
                for t in layer.local:
                    row = t[new_id[m] % epr]
                    row.copy_(self.recv[offset : offset + row.numel()])
                    offset += row.numel()
        index = torch.tensor(perm, device=layer.counts.device)
        for t in layer.world:
            t.copy_(t.index_select(0, index))
        if layer.refresh is not None:
            layer.refresh()
        layer.counts.copy_(layer.counts.index_select(1, index))
        own = slice(me * epr, (me + 1) * epr)
        if not torch.equal(
            self._fingerprint(layer), before.index_select(0, index)
        ) or not torch.equal(
            layer.world[-1][own].reshape(epr, -1).view(torch.uint8), layer.local[-1]
        ):
            raise RuntimeError("Ergo expert rebalance: tensors do not match the plan")
