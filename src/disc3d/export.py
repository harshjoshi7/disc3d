"""Export the outer surface of the tetrahedral mesh with nodal results for the browser viewer."""
from __future__ import annotations

import json

import numpy as np

# corner-node faces of a tetrahedron (outward orientation for positive volume)
TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def boundary_triangles(elems):
    """Faces that belong to exactly one tetrahedron (corner nodes only)."""
    f = elems[:, :4][:, TET_FACES].reshape(-1, 3)
    key = np.sort(f, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return f[cnt[inv.ravel()] == 1]


def write_viewer_data(path, nodes, elems, fields: dict, meta: dict):
    tris = boundary_triangles(elems)
    used = np.unique(tris)
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    data = {
        "positions": np.round(nodes[used] * 1e3, 4).ravel().tolist(),   # mm
        "indices": remap[tris].ravel().tolist(),
        "fields": {k: {"values": np.round(v[used], 3).tolist(), "unit": u} for k, (v, u) in fields.items()},
        "meta": meta,
    }
    path.write_text("window.DISC3D = " + json.dumps(data, separators=(",", ":")) + ";\n")
    return len(tris)
