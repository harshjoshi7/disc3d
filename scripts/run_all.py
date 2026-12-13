"""Full disc3d study. Needs CalculiX: set CCX to the ccx executable.

1. Verification: plate with a hole (thin: against the handbook Kt; thick: 3D thickness effect).
2. Sector without holes against the AxiDisc axisymmetric solution (same loads).
3. Sector with holes: mesh convergence of the hole peak stress.
4. Hole peak against the AxiDisc Kirsch estimate; LCF life with the 3D peak.
5. CAD (STEP), viewer data and figures.
Writes results/results.json, results/figures/*.png, results/disc_sector.step, viewer/data.js.
With --out DIR everything (results, figures, STEP, viewer data.js and solver scratch) goes to DIR
instead, and the tracked references are left untouched.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from axidisc.analysis import analyse  # noqa: E402
from axidisc.lifing import lcf_life  # noqa: E402
from axidisc.materials import TI64  # noqa: E402

from disc3d.benchmark import plate_with_hole  # noqa: E402
from disc3d.cad import SectorModel, build_sector, check_sector, export  # noqa: E402
from disc3d.export import write_viewer_data  # noqa: E402
from disc3d.mesh import mesh_step  # noqa: E402
from disc3d.solve import solve  # noqa: E402

OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv else None
RES = OUT if OUT else ROOT / "results"
FIG = RES / "figures"
WORK = OUT / "work" if OUT else ROOT / "work"           # solver scratch (git-ignored)
VIEWER_DATA = OUT / "viewer_data.js" if OUT else ROOT / "viewer" / "data.js"
FIG.mkdir(parents=True, exist_ok=True)


def sector_run(m, tag, h_hole=0.0006, h_fillet=0.0005, h_far=0.006):
    step = WORK / f"{tag}.step"
    WORK.mkdir(exist_ok=True)
    solid = build_sector(m)
    export(solid, step)
    tm = mesh_step(step, h_far=h_far, h_hole=h_hole, h_fillet=h_fillet,
                   hole_axis=(m.r_hole, 0.0) if m.with_hole else None,
                   fillet_ranges=list(m.disc.fillet_ranges().values()))
    t = time.time()
    r = solve(tm, m, WORK / tag)
    return solid, tm, r, time.time() - t


def locations(m, tm, r):
    X = tm.nodes
    rad = np.hypot(X[:, 0], X[:, 1])
    s1 = r.principal_max()
    sr, st, sz, _ = r.cylindrical(X)
    out = {"bore_s1_MPa": float(s1[r.ns.bore].max() / 1e6)}
    lo, hi = m.disc.fillet_ranges()["hub fillet"]
    surf = X[:, 2] > 0.5 * m.disc.w_web  # upper surface region (fillets sit above the web mid-plane)
    sel = (rad > lo - 0.002) & (rad < hi + 0.002) & surf
    out["hub_fillet_s1_MPa"] = float(s1[sel].max() / 1e6)
    th = np.arctan2(X[:, 1], X[:, 0])
    ur = r.U[:, 0] * np.cos(th) + r.U[:, 1] * np.sin(th)
    out["rim_growth_mm"] = float(ur[r.ns.rim].max() * 1e3)
    if m.with_hole and len(r.ns.hole):
        h = r.ns.hole
        j = h[np.argmax(s1[h])]
        out["hole_peak_s1_MPa"] = float(s1[j] / 1e6)
        out["hole_peak_z_mm"] = float(X[j, 2] * 1e3)
        out["hole_peak_angle_deg"] = float(np.degrees(np.arctan2(X[j, 1], X[j, 0] - m.r_hole)))
        far = (np.abs(rad - m.r_hole) < 0.001) & (np.abs(th - m.alpha) < 0.01)
        out["mid_pitch_sr_MPa"] = float(sr[far].mean() / 1e6)
        out["mid_pitch_st_MPa"] = float(st[far].mean() / 1e6)
    return out


def main():
    t0 = time.time()
    out = {}
    # 1. verification on a plate with a hole ---------------------------------------------
    out["plate_thin"] = plate_with_hole(WORK / "plate_thin", h_hole=0.0002, half_l=0.16, half_t=0.0005)
    out["plate_thick"] = plate_with_hole(WORK / "plate_thick", h_hole=0.0002, half_l=0.16, half_t=0.002)
    print("plates", out["plate_thin"]["error"], out["plate_thick"]["Kt_peak_3d"])

    # 2. no-hole sector vs axisymmetric ------------------------------------------------------
    ref = analyse()
    out["axisym"] = {"bore_s1_MPa": ref.locations["bore"].sigma_1 / 1e6,
                     "hub_fillet_s1_MPa": ref.locations["hub fillet"].sigma_1 / 1e6,
                     "rim_growth_mm": float(ref.total.u[ref.mesh.rim_nodes, 0].max() * 1e3),
                     "kirsch_hole_MPa": ref.locations["web hole"].sigma_1 / 1e6,
                     "kirsch_life": ref.locations["web hole"].lcf.cycles,
                     "membrane_sr_MPa": ref.locations["web hole"].membrane[1] / 1e6,
                     "membrane_st_MPa": ref.locations["web hole"].membrane[0] / 1e6}
    m0 = SectorModel(with_hole=False)
    solid0, tm0, r0, t_s = sector_run(m0, "nohole")
    out["nohole"] = {**locations(m0, tm0, r0), "nodes": len(tm0.nodes), "elements": len(tm0.elems), "solve_s": t_s}
    v_cad, v_ref = check_sector(solid0, m0)
    out["cad_volume_check"] = {"cad_cm3": v_cad * 1e6, "analytic_cm3": v_ref * 1e6}
    print("no hole", out["nohole"])

    # 3. hole sector, mesh convergence --------------------------------------------------------
    m = SectorModel()
    conv = []
    for h in (0.0012, 0.0006, 0.0003):
        solid, tm, r, t_s = sector_run(m, f"hole_{h}", h_hole=h)
        loc = locations(m, tm, r)
        conv.append({"h_hole_mm": h * 1e3, "nodes": len(tm.nodes), "elements": len(tm.elems), "solve_s": t_s, **loc})
        print("hole", conv[-1])
    out["hole_convergence"] = conv
    best = conv[-1]
    out["hole"] = best
    peak = best["hole_peak_s1_MPa"] * 1e6
    out["hole_life_3d"] = lcf_life(peak, TI64).cycles

    # 4. outputs: STEP, viewer, figures ----------------------------------------------------------
    export(solid, RES / "disc_sector.step")
    X = tm.nodes
    th = np.arctan2(X[:, 1], X[:, 0])
    ur = r.U[:, 0] * np.cos(th) + r.U[:, 1] * np.sin(th)
    ntri = write_viewer_data(
        VIEWER_DATA, X, tm.elems,
        {"von Mises stress": (r.von_mises() / 1e6, "MPa"), "max principal stress": (r.principal_max() / 1e6, "MPa"),
         "temperature": (r.T, "°C"), "radial displacement": (ur * 1e3, "mm")},
        {"alpha_rad": m.alpha,
         # solver values (all nodes, incl. mid-side), shown next to the viewer's corner-node maximum
         "solver_peaks": {"max principal stress": {"value": best["hole_peak_s1_MPa"], "where": "web hole, finest mesh"}},
         "description": f"Ti-6Al-4V disc, {m.n_holes} axial web holes, 12,500 rpm, 120 MPa rim load, "
                                              f"150/300 °C bore/rim. CalculiX C3D10, {len(tm.nodes):,} nodes per sector."})
    out["viewer_triangles"] = int(ntri)

    # convergence figure
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.semilogx([c["nodes"] for c in conv], [c["hole_peak_s1_MPa"] for c in conv], "ko-", label="3D FE, hole peak")
    ax.axhline(out["axisym"]["kirsch_hole_MPa"], color="tab:red", ls="--", label="axisymmetric + Kirsch estimate")
    for c in conv:
        ax.annotate(f"{c['h_hole_mm']:.2f} mm", (c["nodes"], c["hole_peak_s1_MPa"]), xytext=(3, 5), textcoords="offset points", fontsize=7)
    ax.set_xlabel("nodes per sector")
    ax.set_ylabel("$\\sigma_1$ at the web hole [MPa]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "hole_convergence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # stress along the hole edge through the thickness, at the peak angle
    h = r.ns.hole
    s1 = r.principal_max()
    ang = np.degrees(np.arctan2(X[h, 1], X[h, 0] - m.r_hole))
    plot_through_thickness(X, s1, h, ang, best, out["axisym"]["kirsch_hole_MPa"], FIG / "hole_through_thickness.png")

    out["runtime_s"] = time.time() - t0
    (RES / "results.json").write_text(json.dumps(out, indent=2))
    print(f"done in {out['runtime_s']:.0f} s")


def plot_through_thickness(X, s1, h, ang, best, kirsch, path, bins=40):
    """Envelope (maximum per thickness band) of sigma_1 on the hole edge near the peak angle."""
    line = h[np.abs(ang - best["hole_peak_angle_deg"]) < 15]
    z = X[line, 2]
    edges = np.linspace(z.min(), z.max(), bins + 1)
    k = np.clip(np.digitize(z, edges) - 1, 0, bins - 1)
    zc = 0.5 * (edges[:-1] + edges[1:])
    env = np.array([s1[line][k == i].max() if np.any(k == i) else np.nan for i in range(bins)])
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(zc * 1e3, env / 1e6, "k.-", ms=4, label="3D FE (max per thickness band)")
    ax.axhline(kirsch, color="tab:red", ls="--", label="Kirsch estimate (2D)")
    ax.set_xlabel("z [mm] (0 = disc mid-plane)")
    ax.set_ylabel("$\\sigma_1$ at the hole edge [MPa]")
    ax.set_title("Through-thickness variation at the hole", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
