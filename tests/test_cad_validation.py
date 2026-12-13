"""Hole-layout validation (before the build) and the post-build check of the sector solid."""
from math import pi, sin

import numpy as np
import pytest

import disc3d.cad as cad
from disc3d.cad import GEOM_TOL, SectorGeometryError, SectorModel, build_sector, verify_sector


@pytest.mark.parametrize("kw", [{}, {"n_holes": 21}, {"with_hole": False}, {"n_holes": np.int64(20)},
                                {"n_holes": 1}, {"n_holes": 2}])
def test_valid_layouts_build_and_verify(kw):
    m = SectorModel(**kw)
    s = build_sector(m)                       # verify=True by default
    v_cad, v_ref = verify_sector(s, m)
    assert abs(v_cad / v_ref - 1) < 1e-6


@pytest.mark.parametrize("kw, msg", [
    ({"r_hole": 0.250}, "inside the flat web"),            # beyond the rim (b = 0.215 m): uncut solid at HEAD
    ({"r_hole": 0.050}, "inside the flat web"),            # at the bore, in the hub
    ({"r_hole": 0.106}, "inside the flat web"),            # hole edge in the hub fillet
    ({"r_hole": 0.171}, "inside the flat web"),            # hole edge in the rim fillet
    ({"n_holes": 0}, "integer >= 1"),                      # ZeroDivisionError at HEAD
    ({"n_holes": -3}, "integer >= 1"),
    ({"n_holes": 2.5}, "integer >= 1"),
    ({"n_holes": True}, "integer >= 1"),
    ({"n_holes": 120}, "overlap"),                         # 2 r sin(pi/120) = 7.853 mm < 8 mm hole diameter
    ({"hole_radius": 0.0}, "finite positive"),
    ({"hole_radius": -0.004}, "finite positive"),
    ({"hole_radius": float("nan")}, "finite positive"),
    ({"r_hole": float("inf")}, "finite positive"),
])
def test_invalid_layouts_rejected_before_build(kw, msg):
    with pytest.raises(SectorGeometryError, match=msg):
        SectorModel(**kw)


def test_no_hole_ignores_hole_parameters():
    m = SectorModel(with_hole=False, r_hole=0.25)          # hole parameters unused without a hole
    assert verify_sector(build_sector(m), m)[0] > 0


def test_spacing_limit():
    n_ok, n_bad = 117, 118                                 # ligament 2 r sin(pi/n) - 2 a either side of zero
    assert SectorModel(n_holes=n_ok).ligament() == pytest.approx(2 * 0.15 * sin(pi / 117) - 0.008)
    assert SectorModel(n_holes=n_ok).ligament() > GEOM_TOL
    with pytest.raises(SectorGeometryError, match="overlap"):
        SectorModel(n_holes=n_bad)
    m = SectorModel(n_holes=n_ok)
    verify_sector(build_sector(m), m)                      # thin (0.055 mm) ligament still builds correctly


def test_fillet_clearance_limits():
    lo, hi = SectorModel().web_span()
    a = 0.004
    for r in (lo + a + 2 * GEOM_TOL, hi - a - 2 * GEOM_TOL):   # hole just inside the flat web
        m = SectorModel(r_hole=r)
        verify_sector(build_sector(m), m)
    for r in (lo + a, hi - a):                                   # tangent to a fillet start: rejected
        with pytest.raises(SectorGeometryError):
            SectorModel(r_hole=r)


def test_post_build_check_detects_missing_cut(monkeypatch):
    """If the hole cut silently fails, the volume and hole-face checks must catch it."""
    m = SectorModel()
    plain = build_sector(SectorModel(with_hole=False))
    with pytest.raises(SectorGeometryError, match="volume"):
        verify_sector(plain, m)
    # a solid with the right volume but no hole face is also rejected
    monkeypatch.setattr(cad, "check_sector", lambda s, mm: (1.0, 1.0))
    with pytest.raises(SectorGeometryError, match="hole face"):
        verify_sector(plain, m)
