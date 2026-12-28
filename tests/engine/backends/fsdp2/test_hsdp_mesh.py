"""HSDP behaviour of the FSDP2 backend with ``ep_size == 1``.

``hsdp_shard_size`` turns the dense-parameter mesh into 2D ``(replicate, dp)``
and the expert mesh into ``(replicate, edp, ep)`` with ``edp == dp`` when
``ep_size == 1``. These multi-process gloo tests pin the layout, the
gradient/norm/optimizer equivalence with plain FSDP, and the Muon / QK-Clip /
CPU-offload paths that inspect the mesh themselves. The sharded-expert layout
(``ep_size > 1``) lives in ``test_expert_hsdp_mesh.py``.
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
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.backends.fsdp2.config import CPUOffloadConfig, FSDPConfig
from torchturbo.engine.backends.fsdp2.optimizers.muon import (
    FSDPDistributedMuon,
    _FSDPStorageLayout,
    _sharded_dp_mesh,
)
from torchturbo.engine.backends.fsdp2.qk_clip import install_qk_clip
from torchturbo.engine.config import (
    EngineConfig,
    MixedPrecisionPolicy,
    MuonOptimizerConfig,
)
from torchturbo.engine.optimizers import (
    MuonParameterSpec,
    MuonPlan,
    MuonRecipe,
    Owned,
)
from torchturbo.parallel import FSDPParallelPlan, FSDPPlacementSpec, FSDPPlanSpec
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.utils.torch_utils import torch_version
from tests.engine.test_qk_clip_distributed import (
    _MLAAttention,
    _make_plan,
    _make_spec,
    _reference_clip,
)

_HAS_GLOO = dist.is_available() and dist.is_gloo_available()
_HAS_FSDP_MUON = torch_version() >= (2, 10, 0)
_WORLD_SIZE = 4
_SHARD_SIZE = 2
_HIDDEN = 8


class _Layer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, hidden, bias=False)
        self.experts = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(x) + self.experts(x)


class _TinyMoE(nn.Module):
    """MoE-shaped toy model: every layer has dense and ``experts`` submodules."""

    def __init__(self, hidden: int = _HIDDEN, num_layers: int = 2) -> None:
        super().__init__()
        torch.manual_seed(1729)
        self.config = types.SimpleNamespace()
        self.layers = nn.ModuleList(_Layer(hidden) for _ in range(num_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def get_norm(self):
        return None

    def get_lm_head(self):
        return None


class _MuonModel(nn.Module):
    def __init__(self, values: dict[str, torch.Tensor]) -> None:
        super().__init__()
        for name, value in values.items():
            self.register_parameter(name, nn.Parameter(value))


def _init_gloo(rank: int, world_size: int, init_file: str) -> None:
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo"
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )


def _make_backend(
    *, hsdp_shard_size: int | None, ep_size: int = 1
) -> tuple[FSDP2Backend, FSDPParallelPlan]:
    # fp32 keeps the sharded model numerically identical to the plain reference.
    backend = FSDP2Backend(
        EngineConfig(
            mixed_precision=MixedPrecisionPolicy.FP32,
            backend_config=FSDPConfig(hsdp_shard_size=hsdp_shard_size),
        ),
        CpuRuntime(),
    )
    plan = FSDPParallelPlan(
        plan={
            "layers.*.experts": FSDPPlanSpec(
                placement=FSDPPlacementSpec(Shard(0), "edp")
            )
        },
        ep_size=ep_size,
    )
    return backend, plan


def _prepare(backend: FSDP2Backend, plan: FSDPParallelPlan) -> _TinyMoE:
    model = _TinyMoE()
    model = backend.setup_model_topology(model, plan)
    return backend.apply_parallel_plan(model, plan)


def _group_ranks(group) -> list[int]:
    return [
        dist.get_global_rank(group, index)
        for index in range(dist.get_world_size(group))
    ]


def _per_rank_input(rank: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(100 + rank)
    return torch.randn(4, _HIDDEN, generator=generator)


def _spawn(worker, tmp_path, *extra) -> None:
    mp.spawn(
        worker,
        args=(_WORLD_SIZE, str(tmp_path / "init"), *extra),
        nprocs=_WORLD_SIZE,
        join=True,
    )


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def _run_layout_test(rank: int, world_size: int, init_file: str, ep_size: int) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        backend, plan = _make_backend(hsdp_shard_size=_SHARD_SIZE, ep_size=ep_size)
        model = _prepare(backend, plan)

        mesh = backend._world_mesh
        assert mesh.mesh_dim_names == ("replicate", "dp")
        assert tuple(mesh.mesh.shape) == (world_size // _SHARD_SIZE, _SHARD_SIZE)
        assert list(mesh.get_coordinate()) == [rank // _SHARD_SIZE, rank % _SHARD_SIZE]
        assert backend._dp_shard_size == _SHARD_SIZE
        assert backend._dp_replicate_size == world_size // _SHARD_SIZE
        # The expert mesh splits every dense dp block into (edp, ep) and
        # shares the dense replicate groups.
        assert backend._mesh.mesh_dim_names == ("replicate", "edp", "ep")
        assert tuple(backend._mesh.mesh.shape) == (
            world_size // _SHARD_SIZE,
            _SHARD_SIZE // ep_size,
            ep_size,
        )
        assert backend._mesh.get_coordinate()[0] == rank // _SHARD_SIZE
        assert backend.get_dp_info()["dp_size"] == world_size
        assert backend.get_ep_info()["ep_size"] == ep_size
        assert "hsdp=2x2, expert_hsdp=2x2" in repr(backend)

        assert isinstance(model, FSDPModule)
        for layer in model.layers:
            assert isinstance(layer, FSDPModule)
            assert isinstance(layer.experts, FSDPModule)
            dense = layer.dense.weight
            assert isinstance(dense, DTensor)
            assert dense.device_mesh.mesh_dim_names == ("replicate", "dp")
            assert tuple(dense.placements) == (Replicate(), Shard(0))
            assert dense.to_local().shape == (_HIDDEN // _SHARD_SIZE, _HIDDEN)
            experts = layer.experts.weight
            assert isinstance(experts, DTensor)
            # Experts get HSDP over the S_e ranks of the dense block that hold
            # the same experts (S_e = S // ep), replicated like dense params.
            expert_shard_size = _SHARD_SIZE // ep_size
            assert experts.device_mesh == backend._expert_mesh
            assert experts.device_mesh.mesh_dim_names == ("replicate", "edp")
            assert tuple(experts.placements) == (Replicate(), Shard(0))
            assert experts.to_local().shape == (
                _HIDDEN // expert_shard_size,
                _HIDDEN,
            )

        # Dense gradient reduction runs over the consecutive shard group only.
        shard_start = (rank // _SHARD_SIZE) * _SHARD_SIZE
        assert _group_ranks(backend._dense_grad_reduce_group()) == [
            shard_start + offset for offset in range(_SHARD_SIZE)
        ]
        assert _group_ranks(mesh["dp"].get_group()) == _group_ranks(
            backend._dense_grad_reduce_group()
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
@pytest.mark.parametrize("ep_size", [1])
def test_hsdp_mesh_and_placements(tmp_path, ep_size):
    _spawn(_run_layout_test, tmp_path, ep_size)


# --------------------------------------------------------------------------- #
# Numerics: gradients, grad-norm, AdamW, CPU-offload clip
# --------------------------------------------------------------------------- #


def _run_numeric_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        backend, plan = _make_backend(hsdp_shard_size=_SHARD_SIZE)
        model = _prepare(backend, plan)
        # Plain model with the same initial weights: per-rank data, world mean.
        reference = _TinyMoE()
        x = _per_rank_input(rank)
        reference(x).sum().backward()
        for param in reference.parameters():
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= world_size

        model(x).sum().backward()
        params = dict(model.named_parameters())
        reference_params = dict(reference.named_parameters())
        for name, expected in reference_params.items():
            actual = params[name]
            assert isinstance(actual, DTensor)
            torch.testing.assert_close(
                actual.grad.full_tensor(), expected.grad, rtol=1e-5, atol=1e-6
            )
            # Dense shards replicate across groups bit-for-bit (expert shards
            # on the 1D edp mesh differ per rank by design).
            if actual.device_mesh.ndim == 2:
                shard = actual.grad.to_local().clone()
                gathered = [torch.empty_like(shard) for _ in range(world_size)]
                dist.all_gather(gathered, shard)
                peer = (rank + _SHARD_SIZE) % world_size
                assert torch.equal(gathered[rank], gathered[peer])

        # FSDP2's DTensor norm path: one global norm, no overcount per replica.
        all_params = list(model.parameters())
        total_norm = backend.clip_grad_norm_(all_params, max_norm=1e9)
        expected_norm = torch.linalg.vector_norm(
            torch.stack([param.grad.norm(2) for param in reference.parameters()]), 2
        )
        torch.testing.assert_close(total_norm, expected_norm)

        # CPU-offload FULL path reduces dense shards over the dp group only.
        dense_params = [layer.dense.weight for layer in model.layers]
        reference_dense = [
            reference_params[f"layers.{index}.dense.weight"]
            for index in range(len(model.layers))
        ]
        offload_norm = backend._clip_grad_norm_cpu_offload(
            [], dense_params, [], 1e9, 2.0
        )
        torch.testing.assert_close(
            offload_norm,
            torch.linalg.vector_norm(
                torch.stack([param.grad.norm(2) for param in reference_dense]), 2
            ),
        )
        offload_inf_norm = backend._clip_grad_norm_cpu_offload(
            [], dense_params, [], 1e9, float("inf")
        )
        torch.testing.assert_close(
            offload_inf_norm,
            torch.stack([param.grad.abs().amax() for param in reference_dense]).amax(),
        )
        # Expert shards are unique per rank (edp), so mixing them in still
        # reproduces the full norm.
        expert_params = [layer.experts.weight for layer in model.layers]
        mixed_norm = backend._clip_grad_norm_cpu_offload(
            expert_params, dense_params, [], 1e9, 2.0
        )
        torch.testing.assert_close(mixed_norm, expected_norm)

        # One AdamW step on the 2D DTensors matches the plain reference.
        torch.optim.AdamW(all_params, lr=0.1).step()
        torch.optim.AdamW(reference.parameters(), lr=0.1).step()
        for name, expected in reference_params.items():
            torch.testing.assert_close(
                params[name].full_tensor(), expected, rtol=1e-5, atol=1e-6
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_hsdp_gradients_norms_and_adamw_match_fsdp(tmp_path):
    _spawn(_run_numeric_test, tmp_path)


# --------------------------------------------------------------------------- #
# Validation and disabled path
# --------------------------------------------------------------------------- #


def _run_validation_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        for shard_size in (None, world_size):
            backend, plan = _make_backend(hsdp_shard_size=shard_size)
            backend._init_mesh(plan)
            assert backend._world_mesh.ndim == 1
            assert backend._world_mesh.mesh_dim_names == ("dp",)
            assert backend._dp_shard_size == world_size
            assert backend._dp_replicate_size == 1
            assert backend._dense_grad_reduce_group() is dist.group.WORLD
            assert "hsdp" not in repr(backend)

        backend, plan = _make_backend(hsdp_shard_size=3)
        with pytest.raises(ValueError, match="must divide the world size"):
            backend._init_mesh(plan)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_hsdp_disabled_keeps_1d_mesh_and_invalid_size_is_rejected(tmp_path):
    _spawn(_run_validation_test, tmp_path)


def test_hsdp_shard_size_config_validation():
    assert FSDPConfig().hsdp_shard_size is None
    assert FSDPConfig(hsdp_shard_size="8").hsdp_shard_size == 8
    for invalid in (0, -2, "eight", "", True, 2.5):
        with pytest.raises(ValueError, match="hsdp_shard_size"):
            FSDPConfig(hsdp_shard_size=invalid)


def test_node_misalignment_only_warns(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    warnings: list[str] = []
    from torchturbo.engine.backends.fsdp2 import backend as backend_module

    monkeypatch.setattr(
        backend_module,
        "logger",
        types.SimpleNamespace(
            warning_rank0=lambda message, *args: warnings.append(message % args)
        ),
    )
    # 64 ranks, 8 per node: 2-rank shard groups stay inside a node ...
    FSDP2Backend._warn_if_hsdp_shard_group_spans_nodes(64, 2)
    assert warnings == []
    # ... 16-rank shard groups cover two whole nodes, which keeps the same
    # cross-node share as plain FSDP and therefore warns ...
    FSDP2Backend._warn_if_hsdp_shard_group_spans_nodes(64, 16)
    assert len(warnings) == 1 and "spans 2 whole nodes" in warnings[0]
    warnings.clear()
    # ... and 12-rank shard groups straddle a node boundary.
    FSDP2Backend._warn_if_hsdp_shard_group_spans_nodes(64, 12)
    assert len(warnings) == 1 and "node boundary" in warnings[0]
    warnings.clear()
    # Without torchrun's LOCAL_WORLD_SIZE the check is skipped.
    monkeypatch.delenv("LOCAL_WORLD_SIZE")
    FSDP2Backend._warn_if_hsdp_shard_group_spans_nodes(64, 12)
    assert warnings == []


# --------------------------------------------------------------------------- #
# Muon on the 2D mesh
# --------------------------------------------------------------------------- #


def _run_muon_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        mesh = init_device_mesh(
            "cpu",
            (world_size // _SHARD_SIZE, _SHARD_SIZE),
            mesh_dim_names=("replicate", "dp"),
        )
        dp_mesh = _sharded_dp_mesh(mesh)
        assert dp_mesh.mesh_dim_names == ("dp",)
        assert dp_mesh.size() == _SHARD_SIZE
        assert _sharded_dp_mesh(
            init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",))
        ).mesh_dim_names == ("dp",)
        assert (
            _sharded_dp_mesh(
                init_device_mesh("cpu", (world_size, 1), mesh_dim_names=("outer", "inner"))
            )
            is None
        )

        generator = torch.Generator().manual_seed(7)
        value = torch.randn(8, 6, generator=generator)
        gradients = [
            torch.randn(8, 6, generator=torch.Generator().manual_seed(500 + worker))
            for worker in range(world_size)
        ]
        mean_gradient = torch.stack(gradients).mean(0)

        placements = (Replicate(), Shard(0))
        model = _MuonModel({"w": distribute_tensor(value.clone(), mesh, placements)})
        layout = _FSDPStorageLayout("w", model.w)
        shard_start = (rank // _SHARD_SIZE) * _SHARD_SIZE
        assert layout.global_ranks_in_mesh_order == tuple(
            shard_start + offset for offset in range(_SHARD_SIZE)
        )
        assert layout.placements == placements
        assert layout.matches(model.w)

        plan = MuonPlan(
            model,
            recipe=MuonRecipe({"w": MuonParameterSpec(compute_placement=Owned())}),
            config=MuonOptimizerConfig(
                lr=0.03,
                weight_decay=0.2,
                momentum=0.8,
                nesterov=True,
                ns_steps=2,
                adjust_lr_fn=None,
            ),
        )
        optimizer = FSDPDistributedMuon(
            plan,
            device_runtime=CpuRuntime(),
            cpu_offload=CPUOffloadConfig(enabled=False),
        )
        model.w.grad = distribute_tensor(mean_gradient.clone(), mesh, placements)
        optimizer.step()

        reference = torch.optim.Muon(
            [nn.Parameter(value.clone())],
            lr=0.03,
            weight_decay=0.2,
            momentum=0.8,
            nesterov=True,
            ns_steps=2,
            adjust_lr_fn=None,
        )
        reference.param_groups[0]["params"][0].grad = mean_gradient.clone()
        reference.step()
        torch.testing.assert_close(
            model.w.full_tensor(),
            reference.param_groups[0]["params"][0],
            rtol=1e-5,
            atol=1e-6,
        )
        # Replicas compute the same update on identical shards.
        local = model.w.to_local().clone()
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local)
        assert torch.equal(gathered[rank], gathered[(rank + _SHARD_SIZE) % world_size])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
@pytest.mark.skipif(not _HAS_FSDP_MUON, reason="requires torch >= 2.10 FSDP Muon")
def test_hsdp_muon_matches_plain_muon(tmp_path):
    _spawn(_run_muon_test, tmp_path)


# --------------------------------------------------------------------------- #
# QK-Clip on the 2D mesh
# --------------------------------------------------------------------------- #


def _run_qk_clip_test(rank: int, world_size: int, init_file: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        mesh = init_device_mesh(
            "cpu",
            (world_size // _SHARD_SIZE, _SHARD_SIZE),
            mesh_dim_names=("replicate", "dp"),
        )
        spec = _make_spec(2, 2, 1, 2)
        placements = (Replicate(), Shard(0))
        module = _MLAAttention(
            distribute_tensor(torch.ones(6, 2), mesh, placements),
            distribute_tensor(torch.ones(8, 2), mesh, placements),
        )
        optimizer = torch.optim.SGD(module.parameters(), lr=0.0)
        controller = install_qk_clip(_make_plan([module], [spec]), optimizer)
        assert controller._reduction_group is dist.group.WORLD
        assert controller._reduction_size == world_size

        # Ranks observe different maxima; the world MAX reduction must drive
        # the same clip on every replica.
        module.qk_clip_state.record(torch.tensor([100.0 * (rank + 1), 50.0]))
        optimizer.step()

        expected_query, expected_key_value = torch.ones(6, 2), torch.ones(8, 2)
        _reference_clip(
            expected_query,
            expected_key_value,
            torch.tensor([100.0 * world_size, 50.0]),
            spec,
            0.5,
        )
        torch.testing.assert_close(module.query_weight.full_tensor(), expected_query)
        torch.testing.assert_close(
            module.key_value_weight.full_tensor(), expected_key_value
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_GLOO, reason="requires gloo")
def test_hsdp_qk_clip_reduces_maxima_over_world(tmp_path):
    _spawn(_run_qk_clip_test, tmp_path)
