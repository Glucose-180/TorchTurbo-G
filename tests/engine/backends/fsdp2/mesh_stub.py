"""Mesh stand-ins for tests that build a backend without distributed init."""

import types


class MeshStub(dict):
    """Shaped like the 2D ``(edp, ep)`` mesh of plain FSDP."""

    ndim = 2


EXPERT_MESH_STUB = types.SimpleNamespace(ndim=1)
MESH_STUB = MeshStub(edp=EXPERT_MESH_STUB)
