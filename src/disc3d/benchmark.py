"""Verification of the CAD -> Gmsh -> CalculiX chain on a plate with a central hole.

Quarter of a thin plate (half-width W/2, half-length L/2, thickness t) with a central hole of
radius R under uniaxial tension S along x. Symmetry: u_x = 0 on x = 0, u_y = 0 on y = 0,
u_z = 0 on z = 0 (half thickness). Reference: gross-section stress concentration for a finite
width plate (Heywood / Peterson's fit for the net-section factor):
    Kt_net = 3 - 3.14 (d/W) + 3.667 (d/W)^2 - 1.527 (d/W)^3,  Kt_gross = Kt_net / (1 - d/W).
Pilkey & Pilkey (2008), Peterson's Stress Concentration Factors, 3rd ed., chart 4.1 fit.
The peak tangential stress at the hole edge (x = 0, y = R) is compared with Kt_gross * S.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from axidisc.calculix import read_frd, run
from axidisc.materials import TI64
from build123d import Box, BuildPart, Cylinder, Locations, Mode, export_step

from .mesh import mesh_step
from .solve import FACES, _mesh_block, _nset


def kt_reference(d_over_w):
    q = d_over_w
    kt_net = 3 - 3.14 * q + 3.667 * q**2 - 1.527 * q**3
    return kt_net / (1 - q)


def plate_with_hole(workdir: Path, R=0.004, half_w=0.04, half_l=0.08, half_t=0.002, S=100e6,
                    h_hole=0.0004, h_far=0.004, ccx=None):
    workdir.mkdir(parents=True, exist_ok=True)
    with BuildPart() as p:
        with Locations((half_l / 2, half_w / 2, half_t / 2)):
            Box(half_l, half_w, half_t)
        Cylinder(R, 4 * half_t, mode=Mode.SUBTRACT)
    step = workdir / "plate.step"
    export_step(p.part, str(step))
    tm = mesh_step(step, h_far=h_far, h_hole=h_hole, hole_axis=(0.0, 0.0))
    X = tm.nodes
    tol = 1e-7
    nx0 = np.where(np.abs(X[:, 0]) < tol)[0]
    ny0 = np.where(np.abs(X[:, 1]) < tol)[0]
    nz0 = np.where(np.abs(X[:, 2]) < tol)[0]
    on = np.abs(X[:, 0] - half_l) < tol
    faces = [(e, f) for e, c in enumerate(tm.elems) for f, ijk in FACES.items() if all(on[c[i]] for i in ijk)]
    inp = workdir / "plate.inp"
    inp.write_text("*HEADING\nplate with hole\n" + _mesh_block(tm) + _nset("X0", nx0) + _nset("Y0", ny0) + _nset("Z0", nz0)
                   + f"*MATERIAL, NAME=M\n*ELASTIC\n{TI64.E:.6e}, {TI64.nu}\n*SOLID SECTION, ELSET=Eall, MATERIAL=M\n"
                   + "*STEP\n*STATIC\n*BOUNDARY\nX0, 1, 1, 0.\nY0, 2, 2, 0.\nZ0, 3, 3, 0.\n"
                   + "*DLOAD\n" + "".join(f"{e + 1}, P{f}, {-S:.6e}\n" for e, f in faces)
                   + "*EL FILE\nS\n*END STEP\n")
    run(inp, ccx)
    Sn = read_frd(workdir / "plate.frd", "STRESS", len(X), 6)
    edge = np.where((np.abs(X[:, 0]) < tol) & (np.abs(X[:, 1] - R) < 1e-6))[0]
    edge = edge[np.argsort(X[edge, 2])]
    z, sxx = X[edge, 2], Sn[edge, 0]               # sigma_xx along the hole edge line, through the thickness
    avg = np.trapezoid(sxx, z) / (z[-1] - z[0])   # thickness average = generalised plane stress value
    ref = kt_reference(R / half_w)
    return {"Kt_fe": float(avg / S), "Kt_ref": float(ref), "error": float(avg / S / ref - 1),
            "Kt_peak_3d": float(sxx.max() / S), "z_peak_mm": float(z[np.argmax(sxx)] * 1e3),
            "nodes": int(len(X)), "elements": int(len(tm.elems))}
