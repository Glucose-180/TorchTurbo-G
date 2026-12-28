"""MoE expert HSDP: ``hsdp_shard_size`` also shards the experts.

The expert mesh becomes 3D ``(replicate, edp, ep)``: every dense shard group
(``hsdp_shard_size`` consecutive ranks) is split into ``(edp, ep)`` and the
experts of one EP index are FSDP-sharded over the ``edp`` ranks of that block
and replicated across blocks, exactly like the dense parameters. These
8-process gloo tests use ``ep_size=2`` and ``hsdp_shard_size=4``: dense
``(2, 4)``, experts ``(2, 2)`` per EP index.
"""

from __future__ import annotations

import os
import sys
import types
from datetime import timedelta

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")

if "grouped_gemm" not in sys.modules:  # pragma: no cover - env shim
    _gg = types.ModuleType("grouped_gemm")
    _gg.ops = types.SimpleNamespace()
    sys.modules["grouped_gemm"] = _gg

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor, Replicate, Shard

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.backends.fsdp2.optimizers.muon import _sharded_dp_mesh
from tests.engine.backends.fsdp2.test_hsdp_mesh import (
    _HIDDEN,
    _TinyMoE,
    _group_ranks,
    _init_gloo,
    _make_backend,
    _per_rank_input,
    _prepare,
)

_HAS_GLOO = dist.is_available() and dist.is_gloo_available()
_WORLD_SIZE = 8
_SHARD_SIZE = 4
_EP_SIZE = 2
_EXPERT_SHARD_SIZE = _SHARD_SIZE // _EP_SIZE


def _spawn(worker, tmp_path) -> None:
    mp.spawn(
        worker,
        args=(_WORLD_SIZE, str(tmp_path / "init")),
        nprocs=_WORLD_SIZE,
        join=True,
    )


def _expert_plane_ranks(backend: FSDP2Backend) -> list[int]:
    ep_index = backend._mesh.get_local_rank("ep")
    return backend._mesh.mesh[..., ep_index].flatten().tolist()


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def _run_layout_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        backend, plan = _make_backend(hsdp_shard_size=_SHARD_SIZE, ep_size=_EP_SIZE)
        model = _prepare(backend, plan)

        mesh = backend._mesh
        assert mesh.mesh_dim_names == ("replicate", "edp", "ep")
        assert tuple(mesh.mesh.shape) == (
            world_size // _SHARD_SIZE,
            _EXPERT_SHARD_SIZE,
            _EP_SIZE,
        )
        assert list(mesh.get_coordinate()) == [
            rank // _SHARD_SIZE,
            (rank % _SHARD_SIZE) // _EP_SIZE,
            rank % _EP_SIZE,
        ]
        # Expert replicas are the dense replica groups; the shard group is the
        # edp line inside one dense shard block, the EP group stays consecutive.
        assert _group_ranks(mesh["replicate"].get_group()) == _group_ranks(
            backend._world_mesh["replicate"].get_group()
        )
        block_start = (rank // _SHARD_SIZE) * _SHARD_SIZE
        ep_index = rank % _EP_SIZE
        assert _group_ranks(mesh["edp"].get_group()) == [
            block_start + ep_index + _EP_SIZE * offset
            for offset in range(_EXPERT_SHARD_SIZE)
        ]
        assert _group_ranks(mesh["ep"].get_group()) == [
            block_start + (rank % _SHARD_SIZE // _EP_SIZE) * _EP_SIZE + offset
            for offset in range(_EP_SIZE)
        ]
        # Ranks holding the same experts: every EP index appears once per block.
        assert sorted(_expert_plane_ranks(backend)) == [
            other for other in range(world_size) if other % _EP_SIZE == ep_index
        ]
        assert backend.get_ep_info()["ep_size"] == _EP_SIZE
        assert "hsdp=4x2, expert_hsdp=2x2" in repr(backend)

        expert_mesh = backend._expert_mesh
        assert expert_mesh.mesh_dim_names == ("replicate", "edp")
        assert expert_mesh.ndim == 2
        # Muon only accepts 1D dp/edp or 2D (replicate, dp) meshes, so the
        # expert mesh is rejected explicitly by the Muon storage layout.
        assert _sharded_dp_mesh(expert_mesh) is None

        for layer in model.layers:
            dense = layer.dense.weight
            assert dense.device_mesh.mesh_dim_names == ("replicate", "dp")
            assert tuple(dense.placements) == (Replicate(), Shard(0))
            assert dense.to_local().shape == (_HIDDEN // _SHARD_SIZE, _HIDDEN)
            experts = layer.experts.weight
            assert isinstance(experts, DTensor)
            assert experts.device_mesh == expert_mesh
            assert tuple(experts.placements) == (Replicate(), Shard(0))
            assert experts.to_local().shape == (_HIDDEN // _EXPERT_SHARD_SIZE, _HIDDEN)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_expert_hsdp_mesh_and_placements(tmp_path):
    _spawn(_run_layout_test, tmp_path)


# --------------------------------------------------------------------------- #
# Numerics: gradients, grad-norm, CPU-offload clip, AdamW
# --------------------------------------------------------------------------- #


def _run_numeric_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        backend, plan = _make_backend(hsdp_shard_size=_SHARD_SIZE, ep_size=_EP_SIZE)
        model = _prepare(backend, plan)
        # Keep MoE gradients unscaled so the norm checks isolate the reduction
        # groups from the engine's 1 / ep_size expert gradient scaling.
        backend.gradient_scaling_factor = 1.0

        # Plain reference with the same initial weights. Dense gradients are
        # the mean over the world; expert gradients are the mean over the ranks
        # sharing this rank's EP index (one expert replica plane).
        reference = _TinyMoE()
        x = _per_rank_input(rank)
        reference(x).sum().backward()
        gathered = {}
        for name, param in reference.named_parameters():
            shards = [torch.zeros_like(param.grad) for _ in range(world_size)]
            dist.all_gather(shards, param.grad)
            gathered[name] = shards
        plane_ranks = {
            ep: [other for other in range(world_size) if other % _EP_SIZE == ep]
            for ep in range(_EP_SIZE)
        }
        expected_grads = {}
        for name, shards in gathered.items():
            if name.endswith("dense.weight"):
                expected_grads[name] = torch.stack(shards).mean(0)
            else:
                expected_grads[name] = torch.stack(
                    [shards[other] for other in plane_ranks[rank % _EP_SIZE]]
                ).mean(0)
        # Per-EP-plane expert statistics: the L2 norm sums squares over planes
        # and the inf norm takes the max over planes.
        plane_mean_grads = {
            ep: [
                torch.stack([shards[other] for other in plane_ranks[ep]]).mean(0)
                for name, shards in gathered.items()
                if name.endswith("experts.weight")
            ]
            for ep in range(_EP_SIZE)
        }
        expert_sq_by_plane = {
            ep: sum(grad.pow(2).sum() for grad in grads)
            for ep, grads in plane_mean_grads.items()
        }
        expert_amax = torch.stack(
            [
                grad.abs().amax()
                for grads in plane_mean_grads.values()
                for grad in grads
            ]
        ).amax()
        for name, param in reference.named_parameters():
            param.grad = expected_grads[name]

        model(x).sum().backward()
        params = dict(model.named_parameters())
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                params[name].grad.full_tensor(), expected, rtol=1e-5, atol=1e-6
            )
        # Every shard (dense and expert) is replicated bit-for-bit across replicas.
        for param in params.values():
            shard = param.grad.to_local().clone()
            shards = [torch.empty_like(shard) for _ in range(world_size)]
            dist.all_gather(shards, shard)
            peer = (rank + _SHARD_SIZE) % world_size
            assert torch.equal(shards[rank], shards[peer])

        # Global norm: dense over the world, experts summed over both EP planes.
        dense_sq = sum(
            grad.pow(2).sum()
            for name, grad in expected_grads.items()
            if name.endswith("dense.weight")
        )
        expert_sq = sum(expert_sq_by_plane.values())
        expected_norm = (dense_sq + expert_sq).sqrt()
        all_params = list(model.parameters())
        torch.testing.assert_close(
            backend.clip_grad_norm_(all_params, max_norm=1e9), expected_norm
        )
        expert_params = [layer.experts.weight for layer in model.layers]
        dense_params = [layer.dense.weight for layer in model.layers]
        # The CPU-offload FULL path reduces expert shards over one replica plane
        # (edp group, then ep group) instead of the world.
        torch.testing.assert_close(
            backend._clip_grad_norm_cpu_offload(
                expert_params, dense_params, [], 1e9, 2.0
            ),
            expected_norm,
        )
        torch.testing.assert_close(
            backend._clip_grad_norm_cpu_offload(expert_params, [], [], 1e9, 2.0),
            expert_sq.sqrt(),
        )
        torch.testing.assert_close(
            backend._clip_grad_norm_cpu_offload(
                expert_params, dense_params, [], 1e9, float("inf")
            ),
            torch.maximum(
                torch.stack(
                    [
                        grad.abs().amax()
                        for name, grad in expected_grads.items()
                        if name.endswith("dense.weight")
                    ]
                ).amax(),
                expert_amax,
            ),
        )

        torch.optim.AdamW(all_params, lr=0.1).step()
        torch.optim.AdamW(reference.parameters(), lr=0.1).step()
        for name, expected in reference.named_parameters():
            torch.testing.assert_close(
                params[name].full_tensor(), expected, rtol=1e-5, atol=1e-6
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_expert_hsdp_gradients_norms_and_adamw_match_reference(tmp_path):
    _spawn(_run_numeric_test, tmp_path)


# --------------------------------------------------------------------------- #
# Rejections and validation
# --------------------------------------------------------------------------- #


def _run_validation_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        # hsdp_shard_size == world size is plain FSDP for both parameter kinds.
        backend, plan = _make_backend(hsdp_shard_size=world_size, ep_size=_EP_SIZE)
        model = _prepare(backend, plan)
        assert backend._mesh.mesh_dim_names == ("edp", "ep")
        assert backend._expert_mesh.ndim == 1
        assert "hsdp" not in repr(backend)
        assert model.layers[0].experts.weight.device_mesh.ndim == 1

        # The expert shard group must fit inside the dense shard group.
        backend, plan = _make_backend(hsdp_shard_size=4, ep_size=8)
        with pytest.raises(ValueError, match="multiple of ep_size"):
            backend._init_mesh(plan)

        backend, plan = _make_backend(hsdp_shard_size=_SHARD_SIZE, ep_size=_EP_SIZE)
        with pytest.raises(NotImplementedError, match="LoRA/PEFT"):
            backend.setup_model_topology(_TinyMoE(), plan, peft_config=object())
        model = _prepare(backend, plan)
        manager = backend.create_checkpoint_manager()
        with pytest.raises(NotImplementedError, match="DCP"):
            manager.save_native(model, "unused")
        with pytest.raises(NotImplementedError, match="DCP"):
            manager.load_native(model, "unused")
        with pytest.raises(NotImplementedError, match="DCP"):
            manager.save_optimizer(model, None, "unused")
        with pytest.raises(NotImplementedError, match="DCP"):
            manager.load_optimizer(model, None, "unused")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_expert_hsdp_validation_and_rejections(tmp_path):
    _spawn(_run_validation_test, tmp_path)
