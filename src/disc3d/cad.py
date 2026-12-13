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
from math import cos, degrees, isfinite, pi, sin, sqrt
from numbers import Integral, Real

from axidisc.geometry import DiscGeometry
from build123d import (Axis, BuildLine, BuildPart, BuildSketch, Cylinder, GeomType, Line, Locations, Mode, Plane,
                       ThreePointArc, export_step, make_face, revolve)

GEOM_TOL = 1e-6      # [m] minimum ligament / clearance: keeps OpenCascade away from tangent cuts
VOLUME_RTOL = 1e-6   # post-build volume check against the revolved-profile (Pappus) volume


class SectorGeometryError(ValueError):
    """The requested sector cannot be built as described (invalid hole layout or failed cut)."""


@dataclass(frozen=True)
class SectorModel:
    disc: DiscGeometry = field(default_factory=DiscGeometry)
    n_holes: int = 20          # number of axial web holes around the disc
    r_hole: float = 0.150      # radius of the hole centres [m]
    hole_radius: float = 0.004 # hole radius [m]
    with_hole: bool = True

    def __post_init__(self):
        self.validate()

    @property
    def alpha(self):
        return pi / self.n_holes   # sector angle [rad]: half a hole pitch

    def web_span(self):
        """Radial extent (r_in, r_out) of the flat, constant-thickness web between the fillets."""
        return float(self.disc._fillet("hub")[1]), float(self.disc._fillet("rim")[0])

    def ligament(self):
        """Material width between neighbouring holes on the hole circle: 2 r sin(pi/n) - 2 a."""
        return 2 * self.r_hole * sin(pi / self.n_holes) - 2 * self.hole_radius

    def validate(self):
        """Reject layouts that the sector model cannot represent, before any CAD is built."""
        n = self.n_holes
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise SectorGeometryError(f"n_holes must be an integer >= 1, got {n!r}")
        if not self.with_hole:
            return                     # plain sector: the hole parameters are not used
        for name in ("r_hole", "hole_radius"):
            v = getattr(self, name)
            if isinstance(v, bool) or not (isinstance(v, Real) and isfinite(v) and v > 0):
                raise SectorGeometryError(f"{name} must be a finite positive length, got {v!r}")
        lo, hi = self.web_span()
        if self.r_hole - self.hole_radius < lo + GEOM_TOL or self.r_hole + self.hole_radius > hi - GEOM_TOL:
            raise SectorGeometryError(
                f"hole r = {self.r_hole:.4f} m +/- {self.hole_radius:.4f} m must lie inside the flat web "
                f"[{lo:.4f}, {hi:.4f}] m (clear of the hub and rim fillets; bore {self.disc.a} m, rim {self.disc.b} m)")
        if n >= 2 and self.ligament() < GEOM_TOL:
            raise SectorGeometryError(
                f"{n} holes of radius {self.hole_radius} m on r = {self.r_hole} m overlap or touch: centre spacing "
                f"2 r sin(pi/n) = {2 * self.r_hole * sin(pi / n):.6f} m, ligament {self.ligament():.6f} m")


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


def build_sector(m: SectorModel, verify: bool = True):
    """Return the build123d solid of the sector. With verify (default) the solid is checked
    after the build (verify_sector) and a SectorGeometryError is raised if it is wrong."""
    m.validate()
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
    solid = part.part
    if verify:
        verify_sector(solid, m)
    return solid


def verify_sector(solid, m: SectorModel, rtol: float = VOLUME_RTOL):
    """Post-build check: a valid solid, volume equal to the revolved profile minus the half hole
    (relative tolerance rtol), and, with a hole, one axial cylindrical face of the hole radius at
    (r_hole, 0). Returns (cad_volume, reference_volume)."""
    if not solid.is_valid:
        raise SectorGeometryError("built sector is not a valid solid")
    v_cad, v_ref = check_sector(solid, m)
    if not abs(v_cad / v_ref - 1) <= rtol:
        raise SectorGeometryError(f"sector volume {v_cad:.6e} m^3 differs from the expected {v_ref:.6e} m^3 "
                                  f"by {v_cad / v_ref - 1:+.2e} (tolerance {rtol:g})")
    holes = [f for f in solid.faces() if f.geom_type == GeomType.CYLINDER and abs(f.radius - m.hole_radius) <= 1e-9
             and abs(f.axis_of_rotation.position.X - m.r_hole) <= 1e-9 and abs(f.axis_of_rotation.position.Y) <= 1e-9]
    if m.with_hole and len(holes) != 1:
        raise SectorGeometryError(f"expected one hole face of radius {m.hole_radius} m at r = {m.r_hole} m, found {len(holes)}")
    return v_cad, v_ref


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
