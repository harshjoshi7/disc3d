"""CalculiX model of the 3D sector: steady heat transfer, then speed + rim load + temperatures.

Boundary conditions
  - both sector cut faces (theta = 0 and theta = alpha): mirror symmetry, i.e. no circumferential
    displacement, imposed in a cylindrical system about the disc axis (*TRANSFORM, TYPE=C);
  - mid-plane z = 0: u_z = 0 (symmetry);
  - thermal: fixed temperatures on the bore and rim faces, all other faces adiabatic (the cut
    faces and the mid-plane are symmetry planes, where adiabatic is exact).
Loads: CENTRIF body force about Z, rim traction as a negative pressure on the rim face
(C3D10 face numbering: 1 = 1-2-3, 2 = 1-4-2, 3 = 2-4-3, 4 = 3-4-1), temperatures from the
thermal job. The ccx executable comes from the CCX environment variable.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from axidisc.analysis import OperatingPoint
from axidisc.calculix import read_frd, run
from axidisc.materials import TI64, Material

from .cad import SectorModel
from .mesh import TetMesh

FACES = {1: (0, 1, 2), 2: (0, 3, 1), 3: (1, 3, 2), 4: (2, 3, 0)}


@dataclass
class NodeSets:
    sym: np.ndarray
    mid: np.ndarray
    bore: np.ndarray
    rim: np.ndarray
    hole: np.ndarray


def node_sets(tm: TetMesh, m: SectorModel, tol=2e-6) -> NodeSets:
    X = tm.nodes
    r = np.hypot(X[:, 0], X[:, 1])
    a = m.alpha
    sym = np.where((np.abs(X[:, 1]) < tol) | (np.abs(-X[:, 0] * np.sin(a) + X[:, 1] * np.cos(a)) < tol))[0]
    mid = np.where(np.abs(X[:, 2]) < tol)[0]
    bore = np.where(np.abs(r - m.disc.a) < tol)[0]
    rim = np.where(np.abs(r - m.disc.b) < tol)[0]
    hole = np.where(np.abs(np.hypot(X[:, 0] - m.r_hole, X[:, 1]) - m.hole_radius) < 1e-5)[0] if m.with_hole else np.array([], int)
    return NodeSets(sym, mid, bore, rim, hole)


def _nset(name, ids):
    ids = [str(i + 1) for i in ids]
    return f"*NSET, NSET={name}\n" + "\n".join(", ".join(ids[k:k + 12]) for k in range(0, len(ids), 12)) + "\n"


def _mesh_block(tm):
    nodes = "".join(f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}\n" for i, (x, y, z) in enumerate(tm.nodes))
    elems = "".join(f"{e + 1}, " + ", ".join(str(n + 1) for n in c) + "\n" for e, c in enumerate(tm.elems))
    return "*NODE, NSET=Nall\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=Eall\n" + elems


def _material(mat, T_ref):
    return (f"*MATERIAL, NAME=M\n*ELASTIC\n{mat.E:.6e}, {mat.nu}\n*DENSITY\n{mat.rho}\n"
            f"*EXPANSION, ZERO={T_ref}\n{mat.alpha:.6e}\n*CONDUCTIVITY\n{mat.k}\n*SPECIFIC HEAT\n{mat.cp}\n"
            "*SOLID SECTION, ELSET=Eall, MATERIAL=M\n")


def rim_faces(tm: TetMesh, ns: NodeSets):
    on = np.zeros(len(tm.nodes), bool)
    on[ns.rim] = True
    out = []
    for e, c in enumerate(tm.elems):
        for f, (i, j, k) in FACES.items():
            if on[c[i]] and on[c[j]] and on[c[k]]:
                out.append((e, f))
    return out


@dataclass
class Result3D:
    T: np.ndarray
    U: np.ndarray        # (n, 3)
    S: np.ndarray        # (n, 6) SXX SYY SZZ SXY SYZ SZX
    ns: NodeSets

    def cylindrical(self, X):
        """sigma_r, sigma_theta, sigma_z, tau_r_theta at nodes."""
        th = np.arctan2(X[:, 1], X[:, 0])
        c, s = np.cos(th), np.sin(th)
        sxx, syy, szz, sxy = self.S[:, 0], self.S[:, 1], self.S[:, 2], self.S[:, 3]
        sr = c * c * sxx + s * s * syy + 2 * c * s * sxy
        st = s * s * sxx + c * c * syy - 2 * c * s * sxy
        trt = (syy - sxx) * c * s + sxy * (c * c - s * s)
        return sr, st, szz, trt

    def principal_max(self):
        S = self.S
        T = np.empty((len(S), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = S[:, 0], S[:, 1], S[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = S[:, 3]
        T[:, 1, 2] = T[:, 2, 1] = S[:, 4]
        T[:, 0, 2] = T[:, 2, 0] = S[:, 5]
        return np.linalg.eigvalsh(T)[:, -1]

    def von_mises(self):
        s = self.S
        return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                       + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))


def solve(tm: TetMesh, m: SectorModel, workdir: Path, op: OperatingPoint = OperatingPoint(),
          mat: Material = TI64, ccx: str | None = None, threads: int = 8) -> Result3D:
    workdir.mkdir(parents=True, exist_ok=True)
    ns = node_sets(tm, m)
    n = len(tm.nodes)
    mesh = _mesh_block(tm)
    # 1. steady heat transfer
    th = workdir / "sector_thermal.inp"
    th.write_text("*HEADING\ndisc3d: steady heat transfer\n" + mesh + _nset("BORE", ns.bore) + _nset("RIM", ns.rim)
                  + _material(mat, op.T_ref)
                  + f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, {op.T_ref}\n"
                  + "*STEP\n*HEAT TRANSFER, STEADY STATE\n1., 1.\n"
                  + f"*BOUNDARY\nBORE, 11, 11, {op.T_bore}\nRIM, 11, 11, {op.T_rim}\n*NODE FILE\nNT\n*END STEP\n")
    run(th, ccx, threads)
    T = read_frd(workdir / "sector_thermal.frd", "NDTEMP", n, 1)[:, 0]
    # 2. static: speed + rim load + temperatures
    temps = "".join(f"{i + 1}, {t:.8f}\n" for i, t in enumerate(T))
    rf = rim_faces(tm, ns)
    st = workdir / "sector_static.inp"
    st.write_text("*HEADING\ndisc3d: speed + rim load + thermal\n" + mesh + _nset("SYM", ns.sym) + _nset("MID", ns.mid)
                  + "*TRANSFORM, NSET=SYM, TYPE=C\n0., 0., 0., 0., 0., 1.\n"
                  + _material(mat, op.T_ref)
                  + f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, {op.T_ref}\n"
                  + "*STEP\n*STATIC\n*BOUNDARY\nSYM, 2, 2, 0.\nMID, 3, 3, 0.\n"
                  + f"*DLOAD\nEall, CENTRIF, {op.omega**2:.10e}, 0., 0., 0., 0., 0., 1.\n"
                  + "*DLOAD\n" + "".join(f"{e + 1}, P{f}, {-op.p_rim:.6e}\n" for e, f in rf)
                  + "*TEMPERATURE\n" + temps
                  + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    run(st, ccx, threads)
    U = read_frd(workdir / "sector_static.frd", "DISP", n, 3)
    S = read_frd(workdir / "sector_static.frd", "STRESS", n, 6)
    return Result3D(T, U, S, ns)
