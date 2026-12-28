"""FSDP2 DeviceMesh helpers shared by the backend and its checkpoint I/O."""

from __future__ import annotations

from torch.distributed.device_mesh import DeviceMesh


def expert_fsdp_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """Return the mesh MoE expert parameters are sharded on.

    ``mesh`` is the backend's ``(edp, ep)`` mesh for plain FSDP, in which case
    experts live on the 1D ``edp`` dimension. With ``hsdp_shard_size`` it is
    the 3D ``(replicate, edp, ep)`` mesh and experts live on the 2D
    ``(replicate, edp)`` sub-mesh: sharded over ``edp``, replicated over
    ``replicate``.
    """
    if mesh.ndim == 3:
        return mesh[("replicate", "edp")]
    return mesh["edp"]
