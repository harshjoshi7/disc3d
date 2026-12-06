"""Quadratic tetrahedral meshing of the STEP geometry with Gmsh, converted to CalculiX C3D10.

Mesh size: global size h_far, refined to h_hole on the hole surface and h_fillet on the fillet
faces, growing linearly with distance (Gmsh Distance + Threshold fields).
Node order of the 10-node tetrahedron differs between Gmsh and CalculiX, so each mid-side node
is assigned to its edge geometrically (closest edge midpoint) instead of relying on a fixed
permutation; element orientation is checked and corrected to a positive volume.
"""
from __future__ import annotations

from dataclasses import dataclass

import gmsh
import numpy as np

# CalculiX C3D10 mid-side nodes 5..10 sit on these corner pairs (0-based corners)
CCX_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


@dataclass
class TetMesh:
    nodes: np.ndarray   # (n, 3)
    elems: np.ndarray   # (ne, 10) CalculiX C3D10 order, 0-based


def _tag_faces(model_faces, predicate):
    return [t for t in model_faces if predicate(t)]


def mesh_step(step_path, h_far=0.006, h_hole=0.0006, h_fillet=0.0008, hole_axis=None,
              fillet_ranges=(), verbose=False) -> TetMesh:
    """hole_axis: (x, y) of the hole axis or None; fillet_ranges: [(r_lo, r_hi), ...]."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        faces = [t for (_, t) in gmsh.model.getEntities(2)]
        hole_faces, fillet_faces = [], []
        for f in faces:
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, f)
            c = gmsh.model.occ.getCenterOfMass(2, f)
            r = np.hypot(c[0], c[1])
            if hole_axis is not None and np.hypot(c[0] - hole_axis[0], c[1] - hole_axis[1]) < 0.02 \
                    and gmsh.model.getType(2, f) == "Cylinder":
                hole_faces.append(f)
            for lo, hi in fillet_ranges:
                if lo - 1e-4 <= r <= hi + 1e-4 and gmsh.model.getType(2, f) != "Plane":
                    fillet_faces.append(f)
        fields = []
        for tags, h in ((hole_faces, h_hole), (fillet_faces, h_fillet)):
            if not tags:
                continue
            d = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(d, "FacesList", tags)
            gmsh.model.mesh.field.setNumber(d, "Sampling", 60)
            th = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(th, "InField", d)
            gmsh.model.mesh.field.setNumber(th, "SizeMin", h)
            gmsh.model.mesh.field.setNumber(th, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(th, "DistMin", 2 * h)
            gmsh.model.mesh.field.setNumber(th, "DistMax", 2 * h + 12 * (h_far - h))
            fields.append(th)
        if fields:
            mn = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(mn, "FieldsList", fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(mn)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_far)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)  # mid-side nodes on the true surfaces
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        X = coords.reshape(-1, 3)
        idx = {int(t): i for i, t in enumerate(tags)}
        etypes, _, enodes = gmsh.model.mesh.getElements(3)
        k = list(etypes).index(11)  # 11 = 10-node tetrahedron
        conn = np.vectorize(idx.get)(enodes[k].reshape(-1, 10).astype(np.int64))
    finally:
        gmsh.finalize()
    # compact node numbering to the nodes used by tetrahedra
    used = np.unique(conn)
    remap = -np.ones(len(X), dtype=np.int64)
    remap[used] = np.arange(len(used))
    X = X[used]
    conn = remap[conn]
    return TetMesh(X, to_ccx_order(X, conn))


def to_ccx_order(X, conn):
    corners = conn[:, :4].copy()
    # orientation: CalculiX needs a positive volume (corner 4 on the positive side of 1-2-3)
    a, b, c, d = (X[corners[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    flip = vol < 0
    corners[flip] = corners[flip][:, [0, 2, 1, 3]]
    mids = conn[:, 4:]
    out = np.empty_like(conn)
    out[:, :4] = corners
    Xm = X[mids]                                                    # (ne, 6, 3)
    for j, (p, q) in enumerate(CCX_EDGES):
        target = 0.5 * (X[corners[:, p]] + X[corners[:, q]])         # (ne, 3)
        dist = np.linalg.norm(Xm - target[:, None, :], axis=2)       # (ne, 6)
        out[:, 4 + j] = mids[np.arange(len(conn)), np.argmin(dist, axis=1)]
    # every mid node must be used exactly once per element
    s = np.sort(out[:, 4:], axis=1)
    assert np.all(s == np.sort(mids, axis=1)), "mid-side node assignment failed"
    return out
