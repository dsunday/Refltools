---
name: rsoxr-fit
description: Fit soft X-ray reflectivity (RSoXR) data with Refltools from plain-text requests — load a data folder, register optical constants, build and derive layer models ("add a SOG2 layer above SOG with ±0.5"), batch CMA-ES fits on GPU, χ²/SLD/reflectivity comparison plots, NUTS/JAXNS uncertainty and evidence, fixed-angle energy-scan fits (KK-linked sld/isld, co-refinement with angle scans). Use whenever the user talks about reflectivity fitting, RSoXR, layer models, SLD / optical constants, Brewer/LAM samples, fitting models, χ² comparisons, NUTS, JAXNS, BlackJAX, posterior or evidence for reflectivity, energy scans / fixed-angle scans.
---

# RSoXR fitting harness (Refltools/rsoxr_harness)

You translate the user's plain-text requests into calls on `rsoxr_harness`, a
project-directory front end to the Refltools pipeline
(`batch.generate_batch_models` → `batch_fit_selected_models_cmaes` → `h5io` →
`gpu_mcmc` / `gpu_nested_sampler`). **Never write ad-hoc notebook-style fitting
code when a harness call exists.** Package docs: module docstrings in
`/homes/dfs1/Refltools/rsoxr_harness/*.py`.

## Environment

```bash
PY=/homes/dfs1/mambaforge/envs/refnxlocal/bin/python
cd /homes/dfs1/Refltools            # package is importable from here
$PY -m rsoxr_harness <command> -p <project> ...
```
Python API (for model building): run `$PY - <<'EOF' ... EOF` from
`/homes/dfs1/Refltools` with `import sys; sys.path.insert(0, '.')` then
`from rsoxr_harness import FitProject, LayerSpec, InstrumentSpec, pm_offset, free_parameter_table`.
For quick non-GPU work prefix `JAX_PLATFORMS=cpu`. Pipe noisy output through
`grep -v "^Loaded\|^Interp"`.

## The project

One project directory per sample campaign, source of truth for everything:
`project.json` (data folder, materials, models + lineage), `fits.h5` (h5io
layout), `figures/`, `logs/` (incl. `chat_log.md`), `jobs/`, `scripts/` (every
script run, numbered — see Protocol 7–8), `uncertainty/`, `sld_exports/`.
Default location: next to the user's notebooks, e.g.
`/homes/dfs1/Reflectivity/Brewer/Nov2025/Brewer10_Fit_NB/Harness_Brewer10`.
Establish the active project once per session (ask if ambiguous) and reuse it.
Any older notebook h5 can be read by plot/fits/nuts/jaxns commands via
`--h5 <file> --sample <name>`.

## Intent → action

| User says | Do |
|---|---|
| "load the data in <folder>" | `ls` the folder first (file naming decides `--file-type`: `*smoothed.dat` → smoothed, `*raw.dat` → raw, otherwise `all`); sample name from the path; `init -p <proj> --sample S --data DIR --file-type T`; report #energies, q-range and point counts per energy, anything odd (short q ranges, R not normalised). |
| "use X for SOC" / "SOG from file F" / "SiO2 from formula at 2.2 g/cc" | `p.add_material(name, kind="file"\|"fit_csv", path=...)` or `kind="formula", formula=, density=`. Standard substrate files: `/homes/dfs1/Refltools/OC/Si_SLD.txt`, `/homes/dfs1/Refltools/OC/SiO2_Dean_SLD.txt`. If unspecified, look at the sample's CMAES notebook (cell with `material_sld_arrays`) and propose those, stated as assumptions. |
| "build Model1: air / SOG 335 ±5 / SOC / SiO2 / Si, SOG SLD ±3" | `p.new_model("Model1", [LayerSpec(...), ...], InstrumentSpec(...), description=...)` — show `p.show_model` before saving (see protocol). |
| "Model2 = Model1 + SOG2 layer above SOG, 15 Å (10–20)" | `p.derive("Model1", "Model2", [ops...], description=...)`; show the diff. |
| "fit SOC pinned to its reference, SOG free, and a thin top layer from a building block / reference spectrum" / "scale the layer by density" / "blend of two materials" / "peak heights free, position and FWHM only a little" | **Optics layers** (below): `LayerSpec(..., optics={...})` / op `set_layer` with `optics=`. Pinned reference ×density = `scale`; blend = `mix`; building block = `peaks`. Shared coefficients ⇒ one global fit over the energy set (like `link`). |
| "…starting from Model2's fit" | add `seed_from="Model2"` to `derive`. |
| "ModelNg = ModelN with SOG thickness/roughness shared across energies (global fit)" | `p.derive("ModelN", "ModelNg", [{"op": "link", "layer": "SOG"}, ...])` (params default thickness+roughness; `"params": "thickness"` for one). Energy set is part of the model: `{"op": "link_energies", "energies": [...], "erange": [lo, hi]}` (default all data energies; resolved to data energies on save). `run fit` on a linked model = ONE global Sep-CMA-ES over its energy set (`--energies/--erange` refused); stored per energy under one run index with `global_chi2_total`; "best" = lowest global total. Report total χ², χ²/(N−P) and the shared values from the job output. Check first with `p.build_global("ModelNg")["checks"]`. Seeding from a per-energy model → shared start = median of the seeded values. |
| "…start only SOC/SiO2 from Model2's fit" | `derive(..., seed_from="Model2", seed_layers=["SOC", "SiO2"])` (instrument too unless `seed_instrument=False`); other layers start from recipe values. Use this when adding/splitting layers — a full seed would stack new layers on an already-full thickness. `derive` without `seed_from` drops the parent's seed. |
| "ModelNa = ModelN from its fit, widen the stuck SOG SLD bounds by 1" | `r, report = p.widen_stuck_sld("ModelN", "ModelNa", "SOG", step=1.0, tol_pct=10)` — seeds from the parent's fit; per energy, widens only the side where the fitted sld/isld ended within tol_pct % of the window (same test as the red "near bound" dots); writes bounds-only energy overrides. Print the report + `show_model`. Imag stuck at the 0 clamp is reported, not widened. |
| "change the bounds of X in ModelN" | `p.edit_model("ModelN", [ops])` — only if unfitted; if frozen, propose deriving a new model (optionally seeded from the fit). |
| "for 270 eV only start SOG at re=…, im=…" | op `set_energy_override` (see ops). "change 270 back" → `clear_energy_override`. |
| "show / list the models", "full model" | `show -p P ModelN` / `models -p P`; full detail = layer table + material sources + ops + per-energy starting SLDs from `build_objectives` + `free_parameter_table`. |
| "plot the loaded SLDs / optical constants" | `plot materials -p P [--models M \| --names A B]` |
| "fit models 1–3" | confirm, then `run fit -p P --models Model1 Model2 Model3 --gpu N --detach`; poll `status`. |
| "how did the fits go" | `status -p P`, `fits -p P [--per-energy]` |
| "bar graph / compare χ²" | `plot chi2 -p P --models ...` (default reduced χ²/N; `--metric raw` = notebook style) |
| "χ² vs energy" | `plot chi2-energy` |
| "compare reflectivity / fits" | `plot refl -p P --models ... [--energies ...\|--erange a b]` |
| "SLD of SOG vs energy for models 2,4 vs the Brewer6 reference" | `plot sld-energy -p P --layer SOG --models Model2 Model4 --ref <material-or-csv> ...` |
| "show ModelNa's new bounds on that SLD plot" | add `--bounds-from ModelNa` to `plot sld-energy` (works for unfitted models; widened energies marked ▲/▼). |
| "thickness of SOC vs energy" | `plot param -p P --param "SOC - thick" --models ...` |
| "depth profiles" | `plot profiles -p P --models ... [--energies ...] [--ref SOG SOC]` |
| "mask the bad points" / "drop that point at 287.8" | Find them from the fit, not the data alone (deep fringe minima look like dropouts): per energy, points with data/model ≪ 1 carrying most of that energy's χ² (`plots._load_objectives` → `o.data.y / o.model(q)`). Pairs with an identical R value are clamped floor values: mask both. `mask -p P --energy E --q q1 [q2] --note "..."` (`p.mask_points`; nearest point within 2e-4); `mask -p P` lists, `--clear [--energy E]`. Data-level, applies to every model; earlier runs no longer reproduce (load_best refuses them) → refit the affected energies (new run index; best = lowest χ²). |
| "drop 295 entirely" / "exclude that energy" | Python API (no CLI yet): `p.exclude_energy(295, note="...")` → removed from data, `p.energies`, every model/run/plot; recorded in `project.json` `data.exclude_energies`; existing fits at that energy are moved (not deleted) to h5 group `<sample>_excluded/<E>`. `p.excluded_energies()` lists; `p.include_energy(E)` undoes both. Before excluding, check whether it was a held/overridden energy in the reduction (`ReducedAuto/reduction_record.csv`) and say so. |
| "save/export Model3's SOG SLD (to seed the next sample)" | `export-sld -p P --model Model3 --layer SOG [--register-as SOG_B9M3]` |
| "check KK consistency" / "KK check of Model2's PS" / "are Re and Im Kramers–Kronig consistent" | `kk -p P --source Model2:PS --formula C8H8 [--density 1.05 \| --density-range lo hi] [--merge lo hi] [--mask lo hi ...] [--name N] [--tol T]` → KK-transforms the fitted Im (formula tails, density fitted unless given), compares with the fitted Re per energy; prints rms ΔRe, rms/(Re span) with a rough verdict (<0.10 consistent, <0.25 roughly), flagged energies (|ΔRe| > tol, default max(1, 10 % of span)) and writes a 3-panel plot. Results in `<project>/kk/<name>/` (kk_table.csv, kk_sld.csv, summary.json). `kk list`, `kk show --name N`; compare models: `plot kk --names N1 N2`. Report the density (and whether it hit the range edge), the verdict and where the mismatch sits. Source can also be a material or CSV (e.g. a NEXAFS-derived table). |
| "fit the energy scans" / "co-refine the angle and energy scans" | `escan add NAME --model M [--seed-model S] --scans … --kk LAYER:FORMULA:RHO …` (see "Energy scans"), show the `describe()` output, confirm, then `escan run NAME --gpu N --detach`; report cost (angle / each scan), scale, geometry at bounds, and Read the four `escan_NAME_*.png`. |
| "fit the energy scans from the NEXAFS" / "NEXAFS-based optical constants" / "peak-fit the isld and use it for the escan" / "fit the density of the escan" | Follow "NEXAFS-constrained energy-scan workflow" below (peak fit → isld fit → escan on the NEXAFS isld basis → density/stoichiometry → plots); it is a guide, not a fixed recipe. |
| "fit the stoichiometry / density of SOG (from Model3's fit / a CSV)" | Register a search: `p.add_stoich(name=, source=, atoms=[...], counts=[...], density_range=(lo, hi), merge_points=, energy_mask=)` — source = material name \| `"Model3:SOG"` (fitted layer SLD) \| CSV path; counts entries int (fixed) \| `[lo, hi]` \| `[lo, hi, step]`. Fragment search: `mode="fragments", fragments=["SiO2", "CH3"], counts=[...]`. State the candidate count (`p.get_stoich(n).n_candidates()`), then `stoich run NAME [NAME2] -p P --detach`; `stoich list` / `stoich show NAME`. **Engine:** the default is the batched closed-form search (`kk_fast_search`): one KK transform per atom/fragment, every candidate then costs a few flops and the density comes out in closed form (exact; agrees with the old per-candidate pool to ~1e-12 in MSE; where the optimum sits on a density bound it is exact while the pool stops ~4e-5 short). One process, ~5·10⁶ candidates/s (6000 candidates ≈ 0.1 s; the pool took ~30 s on 8 workers); above 10⁷ candidates `stoich run` submits it as a GPU job on a free GPU (`nvidia-smi`; or force with `--gpu N`; ~1.5·10⁸/s). Each composition is listed once (`multiplicity` column; C16H16 is C8H8 × 2 and has identical cost, so the shown best formula is the smallest multiple in the grid; `--no-dedupe` lists all). Above 2·10⁶ candidates `results.csv` keeps only the best 20 000 rows (`best.json` `table_truncated`, `n_candidates` = full grid). `best.json` records `engine` (`fast-numpy` / `fast-jax` / `legacy`) and the kkcalc in use — report it. The per-candidate pool (`--no-fast`, spec `fast=False`, or env `REFLTOOLS_KK_FAST=0`) is used automatically if the fast path cannot apply (grid-scan density, `fix_distortions`, residual energies outside `merge_points`) or fails (a warning is logged); it keeps the 50 % CPU cap (`--workers N`). Still fix one count (or use a fixed fragment) when the data cannot fix the overall scale. Best density is refined within ±`refine_density` (default 0.1; this Brent refinement of the best formula can differ from the closed-form ρ by ~1e-4). |
| "proper uncertainty" / "Δχ² intervals" for a stoich run | `stoich chi2 NAME -p P` (needs σ columns 4–5 in the source table, e.g. from `sld_from_jaxns_cache`) → σ-weighted χ² per formula with density profiled, 401-pt χ²(ρ) grid; prints raw-σ and Birge-scaled (Δχ²/(χ²_best/ν)) profile intervals at Δχ²=1 (68%) and 4 (95%); `plot stoich-chi2 --name N`. Several runs (any projects) stacked as rows with shared column limits: `plots.plot_stoich_chi2_rows([(proj, name, label), ...], out=...)`. Prefer Birge-scaled when χ²/ν ≫ 1 or σ are mis-scaled (JAXNS normalize=True tempers σ). Flag interval ends that sit on the count grid edge. Noise model assumes the imaginary SLD fed to KK is exact. |
| "combined C + O (multi-edge) stoichiometry" | `multiedge add NAME -p <O project> --edge C <C project dir>::Model1:MOX spread:Model3b --edge O Model3bx:MOX spread:Model3bw --atoms Sn O C H --counts 12 8:80:4 0:72:4 0 --tie H:C:2.25 --step 270 282 310 330 470 505 560 --density 1 3.5 --scoring both`, then `multiedge run NAME` (foreground, CPU, shares the 50 % cap — another stoich job holding the cap leaves it 1 worker, ~20× slower), `multiedge show NAME` (best + Birge-scaled ρ / wt% intervals, grid-edge flags), `multiedge list`. Module `rsoxr_harness/multiedge.py`. Sources: `Model:Layer` (this project), `<dir>::Model:Layer` (another project), or a table; σ = `columns` \| `spread:<AltModel>` \| number, always ⊕ `--sigma-rel`·|v| ⊕ `--sigma-abs` (3 %, 0.05); optional per-edge erange (`--edge LABEL SRC SIGMA LO HI`). Scoring `twoedge` = absolute multi-edge KK (measured Im spliced into Henke at the trial ρ, no rescale) on Re + step-edge Im; `stepedge` = bare-atom Im at the step points only — weak: an O step from one post-edge point (560 eV) runs to the grid edge (INT_MOX). Results in `stoich/NAME[_stepedge]/` in the `stoich chi2` format (`plot stoich-chi2 --name`). Always extend counts until the optimum is inside the grid. INT_MOX C+O (2026-10-08): C/Sn and ρ robust, O/Sn 3–5 (chemically high, treat as upper bound). |
| "uncertainty with a ±5% RMSE cutoff" | `plot stoich-accept --name N --tol-pct 5` (+ `plots.stoich_accepted(p, N, 5)` for the table: counts, atom and mass fractions, density of every candidate within +tol% of the best). Report ranges of ρ, element ratios and mass fractions, and flag counts whose accepted range touches the grid edge (range is then a lower bound on the uncertainty). Split residual windows: `energy_mask=[[270, 284], [310, 330]]`. |
| "use the JAXNS fits as the stoichiometry target" | `from rsoxr_harness.stoich import sld_from_jaxns_cache; sld_from_jaxns_cache(cache_dir, "SOC", out_csv)` → posterior-median (or `stat="mean"`) SLD + std per energy from notebook `*_jaxns_<E>.npz` caches (e.g. `BrewerN_Fit_NB/ALS_Fits/BrewerN/Uncertainty_M1/`); use out_csv as the stoich source. There is no density "initial guess" — density is bounded-optimised per candidate; centre `density_range` on the user's guess and say so. If the best count sits at a range edge (check `plot stoich-counts`), say the optimum is outside the grid and offer a wider/ratio search (fix one atom, e.g. O=1). |
| "stoichiometry plots" | `plot stoich-results --name N` (top-N bars + KK real/imag), `stoich-density` (RMSE vs ρ), `stoich-counts [--baseline C=40 ...]` (RMSE vs each count/multiplier, others at best), `stoich-overlay --name N [--sim FORMULA:RHO ...]` or `--source S --sim ...` (simulate without fitting). Results in `<project>/stoich/<name>/` (results.csv, best.json, best_kk_sld.csv = KK-consistent SLD of the best formula, registrable as a material). |
| (JAXNS speed) | `parallel_chunk` (default 2, `--parallel-chunk N`, 0 = stock) vmaps the sampler's shell points in pairs: ~1.4x faster, bit-identical results; larger chunks are slower (lane waste). Don't raise it. |
| "run JAXNS / NUTS on Model3 at 285–290" | confirm (time!), `run jaxns\|nuts -p P --model Model3 --erange 285 290 --gpu N --detach` |
| "uncertainty results / evidence" | `unc -p P --models ...`; plots `uncertainty`, `posterior`, `evidence`, `corner` |

## Model building API

```python
p = FitProject.open(PROJ)
p.new_model("Model1", [
    LayerSpec("air"),                                             # constant 0 SLD
    LayerSpec("SOG", "SOG", 335, 7, (330, 340, True), (4, 15, True), sld_offset=pm_offset(3)),
    LayerSpec("SOC", "SOC", 962, 4, (957, 967, True), (2, 20, True), sld_offset=pm_offset(0.1)),
    LayerSpec("SiO2", "SiO2", 17, 3, (15, 20, True), (1, 10, True)),  # no offset → SLD fixed
    LayerSpec("Si", "Si", 0, 5, (0, 0, False), (3, 7, False)),
], InstrumentSpec(scale=10, scale_bounds=(0.1, 50), bkg_bounds=(0.001, 1),
                  dq=0.7, dq_bounds=(0.5, 2.5)), description="...")
print(p.show_model("Model1"))
```
`LayerSpec(name, material, thickness, roughness, thickness_bounds, roughness_bounds,
sld_offset=None, sld_real_bounds=None, sld_imag_bounds=None)`; bounds are
`(lo, hi, vary)`. `pm_offset(re, im=None)` → `{"real": (-re, re, True), "imag": (-im, im, True)}`.

**Ops** (list of dicts for `derive` / `edit_model`):
- `{"op": "add_layer", "name": "SOG2", "above": "SOG" | "below": ..., "like": "SOG", "material": "SOG2", <LayerSpec fields>}` — `like` copies a layer then fields override.
- `{"op": "remove_layer", "name": L}`, `{"op": "move_layer", "name": L, "above"|"below": X}`, `{"op": "rename_layer", "old": A, "new": B}`
- `{"op": "set_layer", "layer": L, <fields>}` (value `None` clears a bound), `{"op": "set_material", "layer": L, "material": M}`
- `{"op": "set_instrument", <InstrumentSpec fields>}`
- `{"op": "set_energy_override", "layer": L, "energy": E | "energies": [...], "sld_real": .., "sld_imag": .., "sld_offset": .., "thickness": .., "roughness": ..}` — SLD bounds re-centre on the new start using the layer's offset.
  Give only `sld_offset` (no sld_real/sld_imag) to re-window the bounds around the tabulated SLD while keeping the current/seeded start (asymmetric OK, e.g. `{"real": (-3, 2, True)}`).
- `{"op": "clear_energy_override", "layer": L?, "energy": E?}`, `{"op": "seed_from_fit", "model": M}`

**Independent materials:** if the user wants a layer's optical constants tracked
separately (e.g. SOG2 from the same file as SOG), register a second material from
the same source (`src = p.material("SOG"); p.add_material("SOG2", kind=src.kind, path=src.path)`)
and `set_material`. Note: each layer's fit parameters are already independent;
only the starting table is shared otherwise — say so.

**Optics layers (linear-combination optical constants, 2026-12-22,
`rsoxr_harness/optics.py`).** Instead of one free sld/isld per energy, a layer's
SLD(E) = Σ cⱼ·Tⱼ(E) with tables Tⱼ and a few free coefficients cⱼ (shared across
energies by default = ONE global CMA-ES fit, `optics["shared"]=False` → per energy):
```python
LayerSpec("TopLayer", "TopRef", 30, 4, (20, 40, True), (1, 8, True), optics={
    "scale": (0.7, 1.3, 1.0),                      # × the layer's material table (density / amplitude); None = fixed 1
    "mix":   [{"name": "B", "material": "SOGres", "coef": (0, 1, 0.2)}],   # blend: + c·table
    "peaks": {"model": "pm", "kk": {"formula": "C12O2H9", "density": 1.3},  # or "fit": <nexafs fit>
              "shift": 0.0, "which": None,         # E_model = E + shift; None = all peaks
              "height": 0.5, "pos_flex": 0.2, "fwhm_flex": 0.1}})   # ± frac / ± eV / ± frac of FWHM
```
- Rigid reference (SOC pinned, density free): `optics={"scale": (lo, hi, 1.0)}`, SOG stays
  `sld_offset`-free as usual. `material` is the reference table (e.g. `export-sld --register-as`,
  or `nexafs export` of the building block).
- Building block = the reference table plus KK-consistent *deviation* tables of the peak
  model (heights `dh:<peak>`, positions `dmu:<peak>`, FWHM `dw:<peak>`). Position / FWHM
  terms are FIRST-ORDER tangent components (coefficient = height × shift), exact only for small
  shifts: the build logs a warning when the error at the flex limits is > 5 % of the peak height
  (1.5 eV peak ±0.2 eV ≈ 5 %). Edge step / baseline come from the reference table (not
  re-fitted). Peak position/width/shift beyond the flex → refit the peak model, don't widen the flex.
- **Exact peaks (2026-12-29):** add `"exact": True` to `peaks` for NONLINEAR peaks: coefficients `dh:<peak>` (height change),
  `pos:<peak>` (shift in eV, ± `pos_flex`) and `fw:<peak>` (FWHM change, ± `fwhm_flex`·FWHM, fraction < 1) enter the exact
  Gaussian, KK real part from the grid response matrix (`SLD_re = c0·ref + M_int·pert`, pert = (c0·h+dh)·G(μ+pos, w+fw) − c0·h·G(μ, w)).
  No tangent error → use it when a peak shifts / broadens by a sizeable fraction of its FWHM; it reduces to the first-order model
  at small pos/fw. Needs the kkcalc fork. Works in global (shared) and per-energy (`shared=False`) fits and in stacks mixing
  exact layers, first-order layers and ordinary per-energy-SLD layers (each optics layer has its own building block). CMA-ES /
  global fits only: NUTS / JAXNS refuse exact layers (clear error); escan still refuses optics layers. `show` prints the
  effective peaks (height, shift, FWHM). Device evaluation = `optics.ExactOptics.eval_jax`, refnx reference = `ExactSLD`
  constraint (the two agree to 1e-10; test `test_optics_exact_peaks`).
- **Reference = the building block (`peaks.reference="model"`, 2026-12-29):** the layer's reference spectrum IS the peak model
  (edge + baseline + peaks at E+shift) on the KK grid (`window`); the real part and tails follow `kk` formula / density
  (`optics.model_reference`; escan convention: end nodes = ρ·tabulated). Use it when composition should be iterated. Default
  workflow = assumed formula/density first, then `rsoxr_harness.composition`: `density_profile(p, model, layer, rhos, ...)`
  (global refit per ρ, warm-started, nothing saved), `parabola_min`, `formula_scan(...)` (one candidate formula at a time),
  `derive_composition_model(...)` then a normal `run fit`. Density, heights and `c:scale` are partly degenerate; carbon-only
  stoichiometry is weakly determined (Brewer4: formula scan flat to 0.3 %, density moves 330 eV vs 270/282 eV). Test
  `test_optics_reference_model_and_composition`.
  **Stage 2 (`reference="composition"` + `kk_ref`, exact peaks only):** pre-/post-edge isld = ρ·Henke absorption of the formula
  (C K step shaped by the peak model's edge location/width), peaks scaled by carbon atom density vs `kk_ref`; density and
  stoichiometry then move the pre/post-edge levels (Si ≈ 80 % of the 270 eV level). Fix `c:scale` = 1. Test
  `test_optics_reference_composition_levels`. Brewer4 example: `Harness_Brewer4_BuildingBlock/scripts/08–10`.
  **Free composition (2026-12-30, opt-in, the fixed route above is unchanged):** `peaks.composition = {"counts": {"Si": [2, 12, 8],
  "C": 18, "O": [8, 28, 16], "H": 2}, "density": [1.2, 1.8, 1.5]}` (number = fixed, [lo, hi, start] = fitted; needs
  `reference="composition"`, `exact`, shared coefficients, and `kk_ref`; fix at least one count, e.g. C, since only ratios
  and ρ matter). Counts and ρ become coefficients `n:<El>`, `rho` of the layer, evaluated inside the jitted model from cached
  per-element tables (`rsoxr_harness/free_composition.py`; the kkcalc offsets are exactly linear in the counts so kkcalc runs once
  per element) — no CPU work or recompile per composition. Works with `run fit` and `composition.fit_recipe_lm`; NUTS/JAXNS
  refuse exact layers. `composition.report_composition(p, model, layer)` → fitted counts / density / mass fractions / r_C. Carbon-edge data
  alone leave a broad composition valley (Brewer4: Si 6–8, C 14–22, O 12–16 within 2 % of χ²) — expect large correlated
  uncertainties; the O edge breaks the degeneracy. Test `test_free_composition_matches_fixed_route_and_recovers_truth`.
- Density × heights is bilinear and not supported: `scale` multiplies the reference table, the
  `dh` terms are absolute isld units. Blend: a·A + b·B (report ρ = a+b, φ = a/(a+b)).
- The job prints the effective peaks after the fit (height ref→fit, shift, ΔFWHM, flags
  for coefficients beyond the flex limit); `optics.effective_peaks(project, recipe, values)`.
- Coefficient names `<layer> - c:scale|c:<mix>|dh:<peak>|dmu:<peak>|dw:<peak>`; stored per energy
  in the h5 like any parameter; `<layer> - sld/isld` hold the derived values (plots work).
- Not supported: `sld_offset`/overrides on an optics layer, escan (guard raises), global NUTS/JAXNS
  (same as `link`). KK tables cached in `<project>/optics/`; kkcalc runs single-threaded
  without adaptive refinement (the escan helper's default `curve_tolerance=0.05` takes minutes on a
  fine 0.1 eV grid).
- GPU: `gpu_reflect.ModelsBatchBuilder` switches to a per-energy linear map for these layers
  (`_linear`); every other model keeps the old scatter path (bit-identical).

## Conventions (this user's data)

- Energies in **eV**; layer order **top → bottom** (air first, Si last).
- `sld_offset` = absolute offset (1e-6 Å⁻²) around the tabulated SLD at each
  energy; "±0.5" → `pm_offset(0.5)`; imag lower bound clamps at 0.
- `scale_bounds` / `bkg_bounds` are **multiplicative** on the start value;
  `bkg=None` = data minimum. **`bkg_bounds=(0.001, 1)` (bkg can only decrease)
  is intentional — do not flag it.** Typical ALS carbon settings: scale 9–10
  (data are not normalised; R ≈ 7 at low q), dq 0.7 fixed. That applies to the
  manual `Reduced/` files (gain-8 open beam vs gain-9 data → ×10); files from the
  reduction harness (`ReducedAuto/`, rsoxr-reduce skill) are gain-corrected,
  R ≈ 0.7–1 at low q, so start scale near 1.
- Models named `Model1, Model2, …`; a second copy of a layer is `SOG2` etc.
- Fitted parameter names: `"<layer> - thick|rough|sld|isld"`, `scale`, `bkg`.
- Fits are per energy and independent; `normalize=False` for CMA-ES,
  `normalize=True` for NUTS/JAXNS (tempered posterior — report it with log Z).

## Protocol

0. **CPU budget:** never use more than 50% of the CPUs, summed over all running CPU jobs. `stoich run` enforces it machine-wide (`stoich.cpu_cap()`, reservation registry; the batched search holds 1 CPU, the per-candidate pool fallback / `--no-fast` up to the cap); do not pass larger worker counts or call `kk_stoichiometry_fit` with `n_workers=None` directly.

1. **Before saving a model:** print `show_model` (layer table + diff vs parent)
   and list every value you assumed rather than were told (files, thicknesses,
   bounds, instrument). Save when the user's request was complete; otherwise
   ask. Sanity-check requested values against the tabulated SLD at that energy
   and mention big departures once.
2. **Frozen models:** a model with fits cannot be edited — derive a new one
   (offer `seed_from`).
3. **Before any `run`:** state models, energies, GPU, settings, rough time, and
   get a yes. Check `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`
   and `status` to pick a free GPU; use `--detach` and poll `status`
   (or wait on the job json with a background loop). Rough times on this box:
   CMA-ES popsize 500, 4 energies ≈ 30 s (early stop); JAXNS 500 live points ≈
   30 min **per energy** (measured before the Dec 2026 kernel/`parallel_chunk`
   speedups, ~2x faster now — re-measure before quoting); NUTS ≈ 2–3 min per energy. Warn before multi-hour jobs.
4. **Figures:** after every `plot`, `Read` the PNG to check it, then give the
   user a clickable markdown link to the file (they cannot see images you Read).
   Describe what it shows in 2–4 lines.
5. **Failures:** `status --job ID --tail 40`; job records keep the traceback.
6. Don't kill processes you didn't start; `pkill -f` patterns can match your own shell — kill by PID.
7. **Save the scripts (user rule, 2026-10-21).** Every Python script that builds
   a model or runs/analyses a fit (heredoc `$PY - <<EOF` blocks included) is
   written to `<project>/scripts/NN_<short_name>.py` (NN = running number, in the
   order run) and executed from that file, not only inline. Each script is
   self-contained and reproducible: absolute project path, the exact model
   build / `derive` / mask / analysis calls, and a header comment with the date
   and purpose. Pure CLI calls (`run fit …`, `plot …`) are recorded as a one-line
   command in `scripts/commands.sh` (appended, with date). Fix a failing script
   in place rather than leaving the broken version; scratch exploration that
   changes nothing may stay inline.
8. **Keep a chat log (user rule, 2026-10-21).** Maintain
   `<project>/logs/chat_log.md`, appended after each assistant turn that did
   work: date/time, the user's request (verbatim or close), what was done
   (scripts/commands by file name), key numbers (χ², fitted values, bounds hit),
   figures made (paths), assumptions stated, and open questions/next step. Plain
   text of the conversation, not tool output dumps. Create it at `init`; if a
   project is started mid-conversation, backfill it from the conversation so far.

## General fitting workflow

General guidance from the user, not absolute: they will override steps or the
order at times; follow their direction when they do. Say which step you are on
when proposing the next action.

1. **Start non-resonant.** Begin with a non-resonant energy (lowest in the
   series, e.g. 230 or 270 eV for carbon) or hard X-ray data if available
   (HXR: follow the HXR fitting guidelines: no q_offset, wide density scan,
   choose ρ by critical-edge dip alignment). Away from an edge the optical
   constants are close to the formula/tabulated values, so thickness is the
   best-determined parameter.
2. **Total thickness + surface roughness.** `new_model("Model0", ...)` with a
   wide thickness window (e.g. 300–1600 Å if unknown), roughness ~1–20, modest
   SLD offsets (re ±3, im ±1), scale free;
   `run fit --models Model0 --energies <E> --restarts 3` (seconds).
   Wrong-basin check: thickness at a window edge + roughness/SiO2 at their max
   = CMA-ES in a wrong fringe basin (seen on PS Oct2019 with 300–1600 Å). Derive
   `Model0b` with the window narrowed around d ≈ 2π/Δq_minima (±~20 %) and
   refit. Fringe estimates only guide the window; they don't replace the fit.
3. **More than one layer?** Look at the data/residuals for beating or
   modulations that one layer can't make (two fringe periods, envelopes), or
   use the user's stated layer structure. If present, refit the non-resonant
   data with those layers to estimate each layer's thickness (split the Model0
   total; bounds that keep the sum near the Model0 value).
4. **NEXAFS starting point.** Check for NEXAFS-derived optical constants
   (δ/β or SLD tables next to the data / in the sample folder). If they exist
   and density + stoichiometry estimates are reasonable, use them as the
   starting optical constants (register as a material; a table that doesn't
   cover all data energies → hybrid with the formula outside its range, since
   the harness holds table end values constant). Starting values matter: each
   energy starts CMA-ES from its own values, and a formula start just past an
   edge is a poor basin. Check energy-scale alignment against the NEXAFS
   (compare fitted Re/Im with the table vs a shift; PS Undated was +0.65 eV);
   shifting = symlinked copy with relabelled energies in a new project.
5. **Initial full-series fit** (Model1): thickness/roughness from steps 2–3 with
   tight bounds (±2–3 %), SLD windows widened where the resonance is
   (`set_energy_override` + `sld_offset`). Then look at where it fits well and
   where it doesn't: χ² vs energy, SLD vs energy (near-bound dots),
   reflectivity overlays at the worst energies. Re-run poor energies with
   `--restarts`; an unchanged χ² across restarts means a model/data limit, not
   the optimizer. Fixed-angle residual features (same θ at every energy) point
   to reduction artifacts, not structure.
   - **Featureless fits (user rule).** If the data show fringes but the fit runs
     straight through them (fit fringe amplitude ≪ data's), absorption or
     thickness is probably too high. Before accepting it, refit those energies
     with total thickness constrained to about the reference (off-edge) value
     (±~0.5 %) and the imaginary SLD brought down (start from the NEXAFS/table
     value; one run capped near the table, one with the normal window). For a
     definitive answer, profile χ² with Im fixed on a grid (Re, thickness,
     roughness, instrument refit) and look for a second basin. Report per
     energy: local minimum (low-Im basin better → use it), bimodal (equal χ²
     → prefer the table-consistent one), or real (high Im genuinely preferred;
     check whether Re is pinned at a bound, a sign of an energy-scale or
     resonance-sharpness problem). PS Undated example: 286.5 eV local minimum
     (Im 8.3 → 2, χ² 6376 → 4541); 286.75 bimodal; 285.15 real but with Re pinned.
6. **Next steps depend on the system and fit quality.**
   - Two-layer systems with reference fits available: compare to the
     references, then test combinations where some layers are tightly
     constrained to the reference SLD (e.g. ±0.1) and others float (e.g. ±1.5);
     see the Brewer Track A/B setup.
   - Then test interface layers: usually 1–3 nm (10–30 Å) at the top or bottom
     of a layer (`add_layer` above/below, own material copy). Use caution:
     thin layers can take unphysical optical constants. Keep their SLD windows
     modest, watch for wild energy-to-energy swings or values far outside the
     parent material's range, and check whether thickness pins to its bounds.
     Prefer the simpler model unless χ²/BIC gain is clear and the values are
     physical.
   - 6a. Depending on the sample, a global fit connecting specified
     parameters across energies (`link` / `link_energies` ops) — e.g. one
     interface-layer thickness/roughness shared by all energies.
7. **KK consistency** once a satisfactory model is chosen:
   `kk --source ModelN:Layer --formula F` (density fitted) — KK-transforms the
   fitted Im and compares with the fitted Re per energy. Compare candidate
   models with `plot kk --names ...`. If far off, iterate the fit (e.g.
   re-centre or tighten SLD windows where ΔRe is flagged, or seed Re from the
   KK curve in `kk_sld.csv`). The match does not need to be perfect; sharp
   resonances sampled at coarse energy steps always leave some residual.
8. **Stoichiometry fit** if desired (`add_stoich` / `stoich run`; see the
   Intent → action table).

## Energy scans (fixed-angle R vs E) — `escan` commands

Reduce first with the rsoxr-reduce skill (`escan` →
`ReducedAuto/EnergyScans/*_Escan_th<θ>_<E0>-<E1>eV.dat`; find them with
`rsoxr_reduce inventory`, not by file name). Work in **sld/isld** (10⁻⁶ Å⁻²).
Module docs: `rsoxr_harness/escan.py`.

```bash
$PY -m rsoxr_harness escan add NAME -p P --model ModelNs --seed-model ModelN \
    --scans <escan_th2.dat> <escan_th3.dat> --kk SOC_surf:C12O2H9:1.53 SOC:C12O2H9:1.53 \
    --window 450 600 --sigma-curv 0.05 --flat SOC_surf:538:0.001 \
    --min-theta 1.5 --high-theta 4 --high-sigma auto --thickness-group SOC_surf,SOC:958:968
$PY -m rsoxr_harness escan run NAME -p P --gpu N [--start last|model|result.npz] --detach
$PY -m rsoxr_harness escan list|show NAME -p P ;  plot escan --name NAME
```
- **Structure comes from a harness model** (layer order, materials, thickness /
  roughness bounds, dq); start values from the best fits of `--seed-model`
  (needed when the model itself is unfitted, e.g. a derived surface-layer model).
  A surface/bulk split = derive a model with `add_layer SOC_surf above SOC like SOC`.
- **KK layers** (`--kk LAYER:FORMULA:DENSITY`): isld = piecewise-linear through free
  node values (a node at every energy-scan point, `--outer-step` eV outside),
  sld = KK(isld) + one offset. Formula/density only set the tails and the pinned
  end values → pick a density whose tabulated pre-edge isld matches the data.
  The window must extend past the data (default −20/+30 eV); its edges are nodes
  pinned to the tabulated isld, so kkcalc's merge rescale is the identity (the log
  prints max |N − I|; a 470–570 window that coincided with the data gave edge
  artefacts — dip/upturn in the last ~5 eV).
- **Other layers follow the recipe**: sld window → free at each angle-scan energy
  (interpolated across the scans, table outside); no window → table; air → const.
- **Priors are per eV** (σ quoted per 0.5 eV): curvature everywhere,
  `--sigma-curv-outside` (default σ/10) stiffer outside the scans so those nodes
  can't act as a KK knob on the in-window sld; `--flat LAYER:E:σ` holds isld flat
  below E (user's sharp-onset rule for a surface layer at the O edge);
  `--sigma-curv-region LO:HI:σ` (repeatable) sets σ over an energy range (outside
  the scans the stiffer of region/outside σ wins) — e.g. carbon: loose over the
  edge, stiff post-edge.
- **Modes**: default co-refinement with the angle scans (one shared angle-scan
  scale, energy scans at scale 1, bkg per energy); `--escan-only` fixes geometry,
  scale and non-KK layers at the seed model's values (user rule: thickness and
  roughness otherwise float — keep them fixed or tightly bounded; use RSoXR fits
  from the same spot, not HXR).
  `--free-scan-scale I [I ...]` (0-based, `--scans` order; bounds `--escan-scale-bounds`,
  default 0.5–1.5) gives those energy scans their own fitted scale (`escale:I` in the
  params) — for a scan whose absolute level disagrees with the rest (Brewer5 O θ=2°,
  below θc, +15–20 % over the whole pre-edge). Report it; it is a diagnosis, not a fix.
- **isld basis** (`--isld-basis`, default `nodes` = free value per grid node):
  `bspline` = clamped cubic B-spline (`--knot-step` in the scans, `--knot-dense
  LO:HI:STEP` finer, `--knot-step-outside` default `--outer-step`), curvature prior
  ∫(isld″)² dE with the same σ / σ-outside / `--sigma-curv-region`; `nexafs` = a
  stored NEXAFS peak model (`--nexafs-fit LAYER:FIT[:SHIFT]` from a `nexafs fit`
  of the isld, energy_shift honoured, or `--nexafs-model LAYER:MODEL[:SHIFT]`),
  its varied params/bounds are the fit params, no curvature prior; refined model →
  `escan/NAME/nexafs_<layer>.json`.
  INT_MOX carbon (2026-10-08, 4°, co-refined): bspline (0.5 eV, 0.2 over 284–293)
  reproduces the node fit (cost within 1.5 %, curves overlap) with 302 vs 719
  params → good default. nexafs (user's notebook peaks, tight bounds, slope fixed
  0) gave physical tails but doubled the cost: ±10–40 % escan misfit at 288–290 eV
  and a broad tilt over 250–350 eV (flat baseline can't follow the pre/post-edge
  trend) → needs a free slope and looser peak bounds to compete.
  ExpAsDep bspline tuning: 2 eV knots off-edge + 0.2 eV over the edge loses
  nothing (168 params). A wider KK window (200–450) only helps with a stiff
  outside prior (`--sigma-curv-outside 0.0005`); with the default (σ/10) the
  outside isld swings to 2× the data and drags the in-window post-edge isld; a
  stiff prior with the auto window (−20/+30 eV) makes artefacts at the scan end.
- Outputs `escan/NAME/`: result.npz, summary.json, `paths_<layer>.csv` (E, sld,
  isld, has-data flag), `free_<layer>.csv`; figures `escan_NAME_{optics,window,escans,angles}.png`.
- GPU memory: the Jacobian is forward-mode in chunks of `escan.JAC_CHUNK` (256)
  parameters; a two-layer carbon fit (~1100 params) needs ~33 GB. Check
  `nvidia-smi` for a GPU with that much free.

### New sample: energy-scan recipe (what "fit the energy scans" means)

The user's intent: KK-consistent sld/isld of the film at each edge, from the
fixed-angle energy scans **co-refined with the angle scans** (shared geometry,
one angle-scan scale that should come out ≈ 1), then a C+O stoichiometry. One
reduction project and one fit project per sample × edge (`Harness_<S>_Auto`,
`Harness_<S>_Oxygen_Auto`). Reference run: Brewer2, 2026-10-08 (`Brewer2_Fit_NB/`).
Defaults below; the user overrides freely.

1. **Reduce both edges** (rsoxr-reduce skill): `init` + `reduce` + `escan` per raw
   folder; review held energies (e.g. 545 eV `SCALE_OUTLIER` accepted on Brewer1/2).
   Always finish with a full `reduce`: a partial `reduce --energies` writes held
   energies and skips cross-energy scale blending.
2. **Compare energy scans with the angle scans** (R at the scan θ read off each
   reduced angle scan, plus an energy-shift test):
   `Data_Reduction/Nov 2025/Brewer2/compare_escan_angle.py` (copy, change SAMPLE).
   Expect ≤ 1 % off-edge, ±10–20 % at steep near-edge energies, ~0 eV shift.
3. **Fit projects + angle-scan models** (flat 1 % errors — user's choice for
   consistency; `output.error_model counting` exists but is a test option):
   - C: Model1 (single SOC, dq 1.8, scale start 1) → Model2 (+`SOC_Surf` skin,
     own material copy) → **Model2g** (`link` SOC_Surf + SOC thickness/roughness,
     `link_energies`; `run fit --gens 10000`, 5000 did not converge).
   - O: Model6 (Brewer recipe, dq 0.7, SiO2 ±5, scale start 1) → Model6s
     (`add_layer SOC_surf above SOC`).
   - Start tables: previous sample's final SLDs if available (register as
     `fit_csv`; for a two-layer table write a 3-column copy per layer). It only
     matters at a few near-edge energies; check where the old fit sits outside
     the new ±window.
4. **Energy-scan fits** (both two-layer, both KK layers, same formula/density —
   the previous sample's stoichiometry, e.g. C25O5H8N4:1.337):
   ```bash
   # carbon (one 4° scan) — Brewer2 C2e1
   escan add C -p PC --model Model2gB2 --seed-model Model2gB --scans <th4.dat> \
     --kk SOC_Surf:F:ρ SOC:F:ρ --sigma-curv 0.5 \
     --sigma-curv-region 284:290:1 300:381:0.05 --flat SOC_Surf:284:0.01 SOC:284:0.01 \
     --min-theta 1.5 --high-theta 4 --high-sigma auto --thickness-group SOC_Surf,SOC:965:985
   # oxygen (2° + 3°) — Brewer2 O2LB2
   escan add O -p PO --model Model6sB --seed-model Model6B --scans <th2.dat> <th3.dat> \
     --kk SOC_surf:F:ρ SOC:F:ρ --window 450 600 --sigma-curv 0.05 --flat SOC_surf:538:0.001 \
     --min-theta 1.5 --high-theta 4 --high-sigma auto --thickness-group SOC_surf,SOC:940:976
   ```
   Report cost (escan / angles), angle-scan scale, geometry at bounds, KK offsets
   (≈ 0 ⇒ formula/density consistent), and Read optics + escans + angles PNGs.
   Show the user the fits to the data, not only the SLDs.
5. **Stoichiometry (C+O, full covariance)** — script, not a harness command:
   `Brewer2_Fit_NB/stoich_brewer2/stoich_fullcov2_brewer2.py` (set PC/PO,
   C_NAME/O_NAME; GPU for the Jacobians, 24 CPU workers, ~10 min). Writes stoich-chi2
   runs `SOC_B2_fullcov2_c{1e-08,1e-06,1e-04}` (→ `plot stoich-chi2 --name`).
   Report the wt% ranges across cutoffs, not one formula (best formula changes
   with the cutoff); flag counts at the grid edge.
6. **Final summary**: `Brewer2_Fit_NB/FinalSummaryPlots/make_final_summary.py`
   (stoichiometry figure, C/O waterfalls, sld CSVs + JSON + README).

**Lessons (Brewer1, 2026-10-06/07)**
- One angle per energy = one equation, two unknowns: a locus; continuity alone
  is prior-driven. Use KK (seeded from the angle fits) or two angles.
- **Critical angle**: θ below θc is surface-sensitive (evanescent), above it
  bulk-sensitive. Opposite-sign misfits at two angles = depth structure → try a
  surface layer. O edge: two-layer beat one layer in every test (also with only
  the 3° scan).
- Angle-scan points below ~1.5° sat 7–30 % under the model (energy-dependent, not
  footprint per user) and pulled the scale to ~0.7–0.9 → `--min-theta 1.5`; the
  channeltron region (> 4°) scatters ~15–25 % → `--high-theta 4 --high-sigma auto`.
  Then the angle-scan scale came out 1.00 and agreed with the energy scans.
- Remaining accepted misfit (O edge): model over-predicts R below θc in the
  weakly absorbing pre-edge (2° scan +5–6 % at 495–525 eV). Ruled out: KK tail
  slope (linear sld term → 0), dq, θ offset, SiO2, normalisation, footprint.
- Per-energy angle fits near an edge often hide a wrong scale (1.1–2.5 at the C
  edge, ~0.72 at the O edge) inside their sld/isld — compare at scale 1.
- Carbon single-angle reference scripts (grid, continuity, pinned KK) and the
  O-edge development scripts: `Brewer1_Fit_NB/Harness_Brewer1_Auto/escan_grid/`,
  `Brewer1_Fit_NB/Harness_Brewer1_Oxygen_Auto/escan_grid/`.

**Lessons (Brewer2, 2026-10-07/08)**
- Carbon two layers vs one (co-refined): two-layer cost 10.9k vs 24.0k, scale
  1.00 vs 0.92. One layer spikes at the angle-scan energies (angle and energy
  scans want different SOC). Two layers with σ 0.5 everywhere oscillate above
  300 eV with surface/bulk anticorrelated → stiff post-edge region (σ 0.05).
- Softer edge prior: carbon σ 1 over 284–290 cost −19 % (σ 2: −28 % but pre-edge
  wiggles); the ±20–30 % escan spikes at 285.5–287.5 eV did not shrink → not
  prior-limited. O edge σ 0.2/0.5 over 530–550: only −5/−7 % and spikes at the
  angle-scan energies → keep 0.05 at the O edge.
- Per-edge thicknesses differ (C surface 63 Å / total 972 Å; O 44 / 960 Å, O at a
  different spot) — user: acceptable (global per edge, different sensitivities).
- Angle-only per-energy fits: scale 0.53–1.83 near the C edge; the global link
  (Model2g) costs only +3 % χ² for 152 fewer parameters (BIC prefers it).

## NEXAFS-constrained energy-scan workflow (general guide, 2026-10-30)

A guide, not a fixed recipe: skip or reorder steps when the data say so. First worked on Brewer1/2 carbon (SOC, θ=4° escan);
status in `Reflectivity/Brewer/Nov2025/TODO.md` section G. Code: `Refltools/nexafs_models.py` (seed peak models),
`nexafs_batch.py` (batch peak fits), `nexafs_cofit.py` (joint fits), `nexafs_escan_plots.py` (final plot); NEXAFS-fit skill
`nexafs-fit` (draft). Outputs go under the sample's `NEXAFS_Fits/`.

1. **Peak-fit the NEXAFS spectrum if there is one** (LARIAT surface spectrum, `*_processed.csv`: pre-edge 0, post-edge ≈ 1.4).
   Notebook-engine fit (`nexafs_batch.fit_one`) or harness `nexafs fit`. Seeds from the notebook models are sample-specific:
   free the π* peak and the edge height/decay, widen bounds (energy ±0.5–1 eV, width ×0.5–1.6+) and check at-bound
   parameters. Several samples of one material: `nexafs_cofit` (shared peak energies/widths, per-sample heights/edge;
   covariance-propagated areas and ratios). SOG baseline: wide bounds, no 291.5 eV peak.
   **Consistency check (similar samples):** peak energies and widths of the *weighted* peaks (area ≥ 3 % of the largest) should
   agree across samples of the same chemistry — flag energy spread > 0.3 eV or width spread > 30 %
   (`python nexafs_cofit.py consistency` → `NEXAFS_Fits/peak_consistency.csv`). Judge only parameters that were free and not at a
   bound in every sample (a fixed/pinned parameter agrees by construction), and note a shared co-fit imposes agreement, so
   test with *independent wide-bounds fits* first and compare their RSS with the co-fit before accepting shared shapes. Weak
   peaks (e.g. 291.5 eV) wander freely and are not judged.
2. **Use that model to fit the isld from the reflectivity fits** (the layer's isld vs energy from the per-energy fits, e.g. an
   `SLD_Fits` CSV or `Model:Layer`). Freeze the peak energies/widths from the NEXAFS fit (the isld grid is sparse) and fit
   heights + edge; scan an **energy shift** between the RSoXR and NEXAFS axes (C edge: −1.25 eV, E_nexafs = E_rsoxr + shift;
   same for all SOC/SOG references — confirm per edge). Register the result as a harness peak model in *absolute isld
   units* (`nexafs.make_model`, baseline = pre-edge isld) and run `nexafs fit -p P --model M --source <csv> --signal isld
   --shift S --weights none`. Free edge decay can go to 0 when 300–310 eV has no data: anchor the tail case by case
   (`fit_isld(tail_decay=…)`), never automatically. `nexafs export --formula F --density ρ` is a quick amplitude check: the
   kkcalc Im rescale (≈1 ⇒ the isld amplitude is consistent with that formula/density; Brewer1 ×0.90, Brewer2 ×0.97).
3. **Fit the escan on the NEXAFS isld basis.** First *simulate* (no fitting) to see what the NEXAFS optics predict:
   ```bash
   $PY -m rsoxr_harness escan add NAME -p P --model M --seed-model M --scans <escan.dat> --kk LAYER:FORMULA:RHO \
       --escan-only --isld-basis nexafs --nexafs-fit LAYER:FITNAME        # or --nexafs-model LAYER:MODEL:SHIFT
   $PY -m rsoxr_harness escan run NAME -p P --gpu N --simulate             # forward model only, start cost
   ```
   Then fit with a *wide-bounds* peak model (energies, widths, heights, edge, baseline, slope free; ~30 params); geometry
   fixed to the model's fitted values (`--escan-only`) unless co-refining. Never leave the KK offset free (step 4).
4. **Refine with density (given a stoichiometry) and then stoichiometry.**
   - `escan add … --no-offset` pins the KK sld offset at 0 so the density, not a free constant, sets the real-part level;
     `escan run NAME -p P --gpu N --fit-density LO HI` runs the outer 1-D density search (a full fit per density; writes
     `escan/NAME/density_scan.csv`, rough σ(ρ), re-runs the spec at the best density). Each point starts from the model, so
     the cost curve can be jagged (local minima: Brewer2's first search gave 1.325/cost 633, the true minimum was 1.301/cost 517) —
     start each density from the *refined* peak model (not the original wide start) and use `--density-tol 0.002` over a narrow range.
   - **Density inside the fit (kkcalc fork, 2026-12-22).** `--kk LAYER:FORMULA:RHO:LO:HI` (spec: `kk` entry `density_bounds`) makes ρ a
     parameter of the ONE fit — sld = ρ·a + M x_int and the end nodes ∝ ρ are smooth in ρ — so no outer scan (one ~15 s fit instead of a
     full fit per density). IMEC Sn12 carbon: starts 1.95–2.05 all converge to ρ 2.0258 / cost 1082.03 (Brent: 2.0227 / 1082.1); a start
     at 2.10 stopped at cost 1089, a start at 2.20 fell into a poor basin (cost 4680, the fixed-ρ cost there is ~4800). So start within
     ~±0.1 g/cm³ of the optimum; `--fit-density` remains the global stage for a wide range. Not available with stock kkcalc or
     `REFLTOOLS_KK_RESPONSE=legacy` (clear error). Fitted value: `params["density:<layer>"]`.
   - **Escan solver (2026-12-22).** `REFLTOOLS_ESCAN_SOLVER=auto|lm|trf` (default auto): on-device bounded Levenberg–Marquardt
     (`rsoxr_harness/lm.py`, one jitted `while_loop`) when ≥ 200 free parameters (`escan.LM_MIN_PARAMS`), else scipy trf. 1096-param
     two-layer "nodes" fit: LM 56 s vs trf 216 s, same cost (8715.043). Small fits: trf is faster (IMEC 42 params: 3.5 s vs 5.8 s warm,
     LM ends 0.02 % higher) — LM needs more, cheaper evaluations. The jitted solve is cached on disk (`~/.cache/rsoxr_jax`,
     `REFLTOOLS_JAX_CACHE=<dir>` or `0` = off), so a second process/density skips the ~30 s compile — for trf too (residual/Jacobian
     jits take their constants as arguments; IMEC 42-param fit 31 s → 9 s warm).
     Large 'nodes' fits use a **chain-rule Jacobian** (J = ∂R/∂g·∂G/∂x with g = optical constants on the energy grid; ∂R/∂g is
     sparse → ~16 JVP colours instead of 1096 columns; checked equal to the dense Jacobian to 1e-13). Sparsity pattern cached in
     the compile-cache dir keyed by content (`chainpat_*.npz`). Brewer2 1096-param fit: 238 s originally → 59 s (LM) → 18 s warm /
     77 s cold. `REFLTOOLS_ESCAN_CHAIN=0` turns it off.
   - **Global (energy-linked) CMA-ES** uses the same compile cache (`FastGlobalFitness` enables it): the jitted generation block
     is a cache hit on re-runs of the same model/data. PS Model3g (45 E, 277 params, pop 500, 1000 gens): 23.7 s cold → 9.6 s warm
     (process 31 → 15 s); steady state is ~9 ms/generation (fitness kernel 8 ms; chunk size 100–500 makes no difference).
   - **KK response speed.** The KK map is built from one grid-only response matrix (cached `kkgrid_*.npz`) plus per-formula offsets
     (`kkoff_*.npz`, 4 kkcalc transforms once); any further density is a scalar multiply (0.02 s vs ~700 transforms per density).
   - Check the refined peaks before accepting: remove peaks that sit within ~0.1 eV of a neighbour (a refit without p3 cost only +2 to +8
     in cost and 3 fewer parameters), and floor FWHM at the escan point spacing (~0.3 eV) — a 0.14 eV peak is fitting single points.
   - The reported σ(ρ) is statistical with the formula, geometry, shift and peak set fixed; **density and stoichiometry are
     correlated** (tails ∝ ρ·Σf), so fit them together only after the density is stable: use the escan's
     `escan/NAME/paths_<layer>.csv` (E, sld, isld) as the source of `add_stoich` / `stoich run` (or the full-covariance
     scripts, see "Energy scans" step 5). Not yet wired into `--fit-density`.
   - An earlier trap: a pinned parameter with zero-width bounds stalls trf (all fits hit max_nfev); the harness now removes
     the pinned offset from the optimised vector.
5. **Plot.** `plot escan --name NAME` (R(E) vs data + ratio; optics; window) — **re-run it after `--fit-density`**, which
   re-fits the final point but does not redraw. `python nexafs_escan_plots.py` draws isld/sld from the escan with every
   NEXAFS peak shaded, the edge, a NEXAFS-axis top ruler and the per-energy NUTS medians with 95 % intervals (raw and Birge-
   scaled by √(χ²/ν) — the raw NUTS widths are far too tight when χ²/N ≫ 1; red crosses = R̂ > 1.05, rerun those energies).

Then (separate step, on the to-do list): a combined fit of the angle scans and the energy scans on the NEXAFS isld basis
(`escan add` without `--escan-only`, geometry per recipe, offset pinned, density fitted).

## Not implemented yet (milestone M6)

Global-fit JAXNS/NUTS (M6 step 2 — `run jaxns` on a linked model is not yet
global), linking SLD across energies,
KK-constrained fitting of angle scans alone (the `kk` command only checks consistency after a fit; KK-linked fits
with energy scans are the `escan` commands), single-angle grid/continuity tools (scripts only, see "Energy scans"). Say so and offer to do it with the underlying Refltools
functions directly.

## Tests

`$PY tests/test_harness.py` from `/homes/dfs1/Refltools` (plain asserts, ~3 min,
CPU). `RSOXR_SLOW=1` also runs real JAXNS on CPU (slow).
