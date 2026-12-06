"""Redraw the through-thickness figure from the finest saved CalculiX run in work/ (no re-solve)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from axidisc.calculix import read_frd  # noqa: E402

from disc3d.cad import SectorModel  # noqa: E402
from disc3d.solve import Result3D  # noqa: E402
from run_all import plot_through_thickness  # noqa: E402

res = json.loads((ROOT / "results" / "results.json").read_text())
best = res["hole"]
run = ROOT / "work" / f"hole_{best['h_hole_mm'] / 1e3}"
text = (run / "sector_static.inp").read_text()
block = text.split("*NODE, NSET=Nall\n")[1].split("*ELEMENT")[0]
X = np.array([[float(v) for v in ln.split(",")[1:4]] for ln in block.strip().splitlines()])
S = read_frd(run / "sector_static.frd", "STRESS", len(X), 6)
m = SectorModel()
s1 = Result3D(None, None, S, None).principal_max()
h = np.where(np.abs(np.hypot(X[:, 0] - m.r_hole, X[:, 1]) - m.hole_radius) < 1e-5)[0]
ang = np.degrees(np.arctan2(X[h, 1], X[h, 0] - m.r_hole))
plot_through_thickness(X, s1, h, ang, best, res["axisym"]["kirsch_hole_MPa"],
                       ROOT / "results" / "figures" / "hole_through_thickness.png")
print("peak check", s1[h].max() / 1e6, "vs", best["hole_peak_s1_MPa"])
