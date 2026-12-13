"""STEP export, mesh validity and viewer-data consistency (temporary folders; tracked results read only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disc3d.cad import SectorModel, build_sector, export  # noqa: E402

RESULTS = json.loads((ROOT / "results" / "results.json").read_text())


def import_step(path):
    from build123d import import_step as imp
    return imp(str(path))


def test_step_round_trip_keeps_volume_and_extent(tmp_path):
    m = SectorModel()
    solid = build_sector(m)
    p = tmp_path / "sector.step"
    export(solid, p)
    back = import_step(p)
    assert back.volume == pytest.approx(solid.volume, rel=1e-9)
    b0, b1 = solid.bounding_box(), back.bounding_box()
    assert np.allclose([b0.min.X, b0.min.Y, b0.min.Z, b0.max.X, b0.max.Y, b0.max.Z],
                       [b1.min.X, b1.min.Y, b1.min.Z, b1.max.X, b1.max.Y, b1.max.Z], atol=1e-9)


def test_tracked_step_is_the_default_model():
    step = import_step(ROOT / "results" / "disc_sector.step")
    solid = build_sector(SectorModel())
    assert step.volume == pytest.approx(solid.volume, rel=1e-9)
    # results.json checks the sector without the hole against its analytic (Pappus) volume
    nohole = build_sector(SectorModel(with_hole=False)).volume * 1e6
    assert nohole == pytest.approx(RESULTS["cad_volume_check"]["cad_cm3"], rel=1e-9)
    assert nohole == pytest.approx(RESULTS["cad_volume_check"]["analytic_cm3"], rel=1e-6)
    assert step.volume * 1e6 < nohole                                              # the hole removes material


def test_coarse_mesh_is_valid(tmp_path):
    from disc3d.mesh import mesh_step
    m = SectorModel()
    p = tmp_path / "sector.step"
    export(build_sector(m), p)
    tm = mesh_step(p, h_far=0.012, h_hole=0.003, h_fillet=0.004, hole_axis=(m.r_hole, 0.0))
    X, E = tm.nodes, tm.elems
    assert E.shape[1] == 10 and E.min() >= 0 and E.max() < len(X)
    a, b, c, d = (X[E[:, i]] for i in range(4))
    vol6 = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    assert (vol6 > 0).all(), f"{int((vol6 <= 0).sum())} inverted or flat tetrahedra"
    assert vol6.sum() / 6 == pytest.approx(build_sector(m).volume, rel=2e-3)        # curved faces: chordal error
    mid = (X[E[:, 0]] + X[E[:, 1]]) / 2                                             # mid-side node 4 lies near edge 0-1
    assert np.abs(X[E[:, 4]] - mid).max() < 0.012
    assert len(np.unique(np.round(X, 9), axis=0)) == len(X)                          # no duplicate nodes


def test_viewer_data_consistent_with_solver_results():
    s = (ROOT / "viewer" / "data.js").read_text()
    d = json.loads(s[s.index("=") + 1:].rstrip().rstrip(";"))
    pos, idx = np.array(d["positions"]).reshape(-1, 3), np.array(d["indices"])
    assert len(idx) % 3 == 0 and len(idx) // 3 == RESULTS["viewer_triangles"]
    assert idx.min() >= 0 and idx.max() < len(pos) and np.isfinite(pos).all()
    for name, f in d["fields"].items():
        v = np.array(f["values"])
        assert len(v) == len(pos) and np.isfinite(v).all(), name
    # sector angle in the viewer equals the model's half hole pitch
    assert d["meta"]["alpha_rad"] == pytest.approx(np.pi / SectorModel().n_holes)
    ang = np.arctan2(pos[:, 1], pos[:, 0])
    assert ang.min() >= -1e-6 and ang.max() <= d["meta"]["alpha_rad"] + 1e-6
    s1 = np.array(d["fields"]["max principal stress"]["values"])
    peak = RESULTS["hole"]["hole_peak_s1_MPa"]
    assert s1.max() <= peak + 0.5 and s1.max() >= 0.98 * peak                       # corner sample vs solver peak
