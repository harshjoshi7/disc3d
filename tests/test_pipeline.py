import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from disc3d.cad import SectorModel, build_sector, check_sector, export
from disc3d.export import boundary_triangles
from disc3d.mesh import CCX_EDGES, mesh_step

HAS_CCX = bool(os.environ.get("CCX") or shutil.which("ccx"))


@pytest.mark.parametrize("hole", [False, True])
def test_cad_volume_matches_revolved_profile(hole):
    m = SectorModel(with_hole=hole)
    s = build_sector(m)
    assert s.is_valid
    v_cad, v_ref = check_sector(s, m)
    assert abs(v_cad / v_ref - 1) < 1e-6


@pytest.fixture(scope="module")
def coarse_mesh(tmp_path_factory):
    m = SectorModel()
    step = tmp_path_factory.mktemp("cad") / "s.step"
    export(build_sector(m), step)
    return m, mesh_step(step, h_far=0.01, h_hole=0.0015, h_fillet=0.002, hole_axis=(m.r_hole, 0.0),
                        fillet_ranges=list(m.disc.fillet_ranges().values()))


def test_mesh_orientation_and_mid_nodes(coarse_mesh):
    m, tm = coarse_mesh
    X, E = tm.nodes, tm.elems
    a, b, c, d = (X[E[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6
    assert vol.min() > 0
    assert abs(vol.sum() / check_sector(build_sector(m), m)[0] - 1) < 1e-3
    # every mid-side node lies close to the midpoint of its CalculiX edge
    h = np.linalg.norm(b - a, axis=1).mean()
    for j, (p, q) in enumerate(CCX_EDGES):
        off = np.linalg.norm(X[E[:, 4 + j]] - 0.5 * (X[E[:, p]] + X[E[:, q]]), axis=1)
        assert off.max() < 0.2 * h


def test_boundary_surface_is_closed(coarse_mesh):
    _, tm = coarse_mesh
    tris = boundary_triangles(tm.elems)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)  # watertight: every edge shared by exactly two surface triangles


@pytest.mark.skipif(not HAS_CCX, reason="CalculiX (CCX) not available")
def test_plate_with_hole_against_handbook(tmp_path):
    from disc3d.benchmark import plate_with_hole
    r = plate_with_hole(Path(tmp_path), h_hole=0.0003, half_l=0.16, half_t=0.0005)
    assert abs(r["error"]) < 0.01
