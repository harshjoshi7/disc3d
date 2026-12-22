# disc3d

**Parametric 3D CAD → mesh → FEA → 3D viewer pipeline for an aero-engine disc sector with axial web holes, built on established open-source tools:** [build123d](https://github.com/gumyr/build123d) (OpenCascade CAD kernel), [Gmsh](https://gmsh.info) (meshing), [CalculiX](http://www.dhondt.de/) (FE solver) and [three.js](https://threejs.org) (browser viewer).

It is the 3D companion of [AxiDisc](https://github.com/harshjoshi7/axidisc), my axisymmetric disc analysis code. AxiDisc can only estimate the stress at the non-axisymmetric web holes with an analytical (Kirsch) factor; disc3d models the holes in 3D and checks that estimate.

> **Scope.** Illustrative geometry, loads and handbook material data (Ti-6Al-4V). For learning and early design screening, not certification. Check every result independently.

![3D viewer](results/figures/viewer.png)

## Pipeline

| Step | Tool | What happens |
|---|---|---|
| CAD | build123d / OpenCascade | The AxiDisc profile (exact lines and fillet arcs) is revolved through half a hole pitch and half a hole is cut; exported as STEP |
| Mesh | Gmsh | Quadratic tetrahedra, refined at the hole and fillets; converted to CalculiX C3D10 node order (mid-side nodes assigned geometrically, orientation checked) |
| Thermal | CalculiX | Steady heat transfer, fixed bore and rim temperatures |
| Stress | CalculiX | Speed (CENTRIF), blade/rim load (pressure on the rim face), temperatures; mirror symmetry on both cut faces in a cylindrical system, mid-plane symmetry |
| Post | Python | Peak stresses, comparison with AxiDisc, LCF life with the AxiDisc lifing model |
| View | three.js | The sector is mirrored and rotated in the browser to show any part of the disc |

Model: 20 holes of 8 mm diameter at r = 150 mm, so one model sector is 9° (half a pitch) and half the thickness.

## Verification

| Check | Result |
|---|---|
| CAD volume vs revolved-profile volume (Pappus) | agree to 6e-10 |
| Plate with a hole, thin (t/d = 0.125), against the handbook Kt (Peterson/Heywood) | Kt 3.040 vs 3.024 (+0.5 %) |
| Sector **without** holes vs AxiDisc axisymmetric solution | bore +0.16 %, hub fillet +0.9 %, rim growth < 0.001 % |
| Hole peak, mesh convergence (hole element 1.2 / 0.6 / 0.3 mm) | 1014 / 994 / 991 MPa (last change 0.26 %) |
| Watertight surface, positive element volumes, mid-node placement | tested |

## Results

| Quantity | AxiDisc (axisymmetric + Kirsch) | disc3d (3D FE) |
|---|---|---|
| Peak σ₁ at the web hole | 951 MPa | **991 MPa (+4.2 %)** |
| Crack-initiation life at the hole (same Neuber + SWT model) | 13,553 cycles | **about 10,340 cycles (−24 %)** |

![through thickness](results/figures/hole_through_thickness.png)

Why the 3D value is higher:
- **Thickness effect.** The web is 16 mm thick around an 8 mm hole. In a thick plate the hole-edge stress peaks inside the material and falls at the free surfaces (about 985 MPa over most of the web, 942 MPa at the surface). The 2D estimate represents the through-thickness average, so it is unconservative inside the web. The plate benchmark shows the same effect: thin plate Kt 3.04, thick plate peak 3.14.
- **Load redistribution.** The holes change the stress field around them: between two holes the radial stress is 465 MPa against 438 MPa in the axisymmetric model.

Because fatigue life is very sensitive to stress, a 4 % higher peak costs about a quarter of the estimated life. This is why non-axisymmetric features of critical parts are checked in 3D.

## Run it

PowerShell, from the project folder (CalculiX needed; e.g. the conda-forge `calculix` package):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:CCX = "C:\path\to\ccx.exe"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_all.py
```

`run_all.py` takes about 7 minutes (five CalculiX solves of up to 250,000 nodes) and writes `results/results.json`, the figures, `results/disc_sector.step` and `viewer/data.js`. Solver scratch files go to `work/` (not in git).

3D viewer:

```powershell
.\.venv\Scripts\python.exe -m http.server 8766 --bind 127.0.0.1 --directory viewer
```

then open http://127.0.0.1:8766. The viewer draws the corner nodes of the surface, so its peak can differ slightly from the solver's (987 vs 991 MPa); use `results/results.json` for values.

## Hole layout checks

`SectorModel` rejects a layout that the sector model cannot represent before any CAD is built (`SectorGeometryError`):

- `n_holes` must be an integer of at least 1.
- `r_hole` and `hole_radius` must be finite and positive.
- The hole must lie inside the flat web, clear of the hub and rim fillets. For the example disc that is r = 0.1077 to 0.1729 m.
- Neighbouring holes must not touch: 2 r sin(π/n) − 2a > 1 µm. For example, 120 holes of 4 mm radius on r = 0.150 m overlap.

After the build, `build_sector` checks that the solid is valid. Its volume must match the revolved profile minus the half hole (relative tolerance 1e-6). With a hole there must be exactly one hole face of the right radius and position. `with_hole=False` ignores the hole parameters.

`run_all.py --out DIR` writes every output, including the viewer data and the solver scratch, to DIR and leaves the tracked results untouched.

## Code map

```
src/disc3d/
  cad.py        parametric sector CAD (build123d), STEP export, volume check
  mesh.py       Gmsh meshing, conversion to CalculiX C3D10
  solve.py      CalculiX thermal + static decks, symmetry, loads, result reading
  benchmark.py  plate with a hole against the handbook Kt
  export.py     surface extraction for the viewer
viewer/         three.js viewer (index.html + generated data.js)
scripts/        run_all.py (full study), replot_from_work.py
```

## Limitations

Linear elastic; steady temperatures with fixed bore and rim values; temperature-independent properties; hole edges without chamfer or surface treatment; the hole size, pitch and loads are illustrative. The LCF estimate uses the estimated strain-life constants and assumptions of AxiDisc.

## Licence

MIT, see [LICENSE](LICENSE). build123d, Gmsh, CalculiX and three.js are separate projects under their own licences (Apache-2.0, GPL-2.0-or-later with exceptions, GPL-2.0-or-later, MIT); this repository calls them but does not include their code.
