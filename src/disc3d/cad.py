"""Parametric 3D CAD of a disc sector with an axial web hole (build123d / OpenCascade).

The meridional profile is the AxiDisc profile (same parameters, exact lines and fillet arcs).
It is revolved about the disc axis (global Z) through half a hole pitch, alpha = pi / n_holes,
and the half of one axial hole that lies in the sector is cut out. With the hole centred on
the symmetry plane theta = 0, the sector has mirror symmetry on both cut faces, and the disc
is also symmetric about its mid-plane z = 0, so only z >= 0 is modelled.

Coordinates: x, y in the disc plane (r = sqrt(x^2 + y^2)), z axial. Units: metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, degrees, pi, sin, sqrt

from axidisc.geometry import DiscGeometry
from build123d import (Axis, BuildLine, BuildPart, BuildSketch, Cylinder, Line, Locations, Mode, Plane,
                       ThreePointArc, export_step, make_face, revolve)


@dataclass(frozen=True)
class SectorModel:
    disc: DiscGeometry = field(default_factory=DiscGeometry)
    n_holes: int = 20          # number of axial web holes around the disc
    r_hole: float = 0.150      # radius of the hole centres [m]
    hole_radius: float = 0.004 # hole radius [m]
    with_hole: bool = True

    @property
    def alpha(self):
        return pi / self.n_holes   # sector angle [rad]: half a hole pitch


def profile_points(g: DiscGeometry):
    """Closed meridional half-profile as a list of segments: ('line', p, q) or
    ('arc', p, mid, q) in (r, z)."""
    fh, fr = g._fillet("hub"), g._fillet("rim")
    R = g.R_fillet

    def arc_mid(f):
        r0, r1, rc, zc = f
        rm = 0.5 * (r0 + r1)
        return (rm, zc - sqrt(R**2 - (rm - rc) ** 2))

    def on_arc(f, r):
        return (r, f[3] - sqrt(max(R**2 - (r - f[2]) ** 2, 0.0)))

    segs = [
        ("line", (g.a, 0.0), (g.b, 0.0)),                       # mid-plane (symmetry)
        ("line", (g.b, 0.0), (g.b, g.w_rim)),                   # rim face
        ("line", (g.b, g.w_rim), (g.r2, g.w_rim)),              # rim top
        ("line", (g.r2, g.w_rim), on_arc(fr, fr[1])),           # rim taper
        ("arc", on_arc(fr, fr[1]), arc_mid(fr), on_arc(fr, fr[0])),  # rim fillet
        ("line", on_arc(fr, fr[0]), on_arc(fh, fh[1])),         # web
        ("arc", on_arc(fh, fh[1]), arc_mid(fh), on_arc(fh, fh[0])),  # hub fillet
        ("line", on_arc(fh, fh[0]), (g.r1, g.w_hub)),           # hub taper
        ("line", (g.r1, g.w_hub), (g.a, g.w_hub)),              # hub top
        ("line", (g.a, g.w_hub), (g.a, 0.0)),                   # bore
    ]
    return segs


def build_sector(m: SectorModel):
    """Return the build123d solid of the sector."""
    segs = profile_points(m.disc)
    with BuildPart() as part:
        with BuildSketch(Plane.XZ) as sk:  # sketch u -> global x (radius), v -> global z (axial)
            with BuildLine():
                for s in segs:
                    if s[0] == "line":
                        Line(s[1], s[2])
                    else:
                        ThreePointArc(s[1], s[2], s[3])
            make_face()
        # Plane.XZ has its normal along -Y; revolve about global Z through +alpha (towards +y)
        revolve(axis=Axis.Z, revolution_arc=degrees(m.alpha))
        if m.with_hole:
            with Locations((m.r_hole, 0.0, 0.0)):
                Cylinder(m.hole_radius, 4 * m.disc.w_hub, mode=Mode.SUBTRACT)
    return part.part


def check_sector(solid, m: SectorModel):
    """Basic geometric sanity: volume against the analytic sector volume (Pappus)."""
    from axidisc.geometry import build_mesh
    from axidisc.fem import _SHAPES, _geom
    mesh = build_mesh(m.disc, 0.002, 0.0003, 6)
    # area-weighted radius of the half profile -> revolved volume = alpha * int r dA
    vol = 0.0
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        for (N, dN), w in _SHAPES:
            r, detJ, _ = _geom(xy, N, dN)
            vol += r * detJ * w
    vol *= m.alpha
    if m.with_hole:
        vol -= 0.5 * pi * m.hole_radius**2 * m.disc.w_web
    return solid.volume, vol


def export(solid, path):
    export_step(solid, str(path))
