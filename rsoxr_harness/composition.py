"""
composition.py
--------------
Density / stoichiometry iteration for building-block optics layers (optics.peaks.reference = 'model').

The layer's reference optical constants are the building block itself, with the KK real part and the tails from the
layer's kk formula / density (optics.model_reference).  The default is an ASSUMED composition (the recipe's kk entry);
this module iterates it: each candidate (formula, density) is scored by a complete global fit of the recipe
(Sep-CMA-ES over the shared building-block / geometry parameters and the per-energy scale/bkg, in process, nothing
saved), warm-started from the best solution so far.  Only the formula offsets a(E) (4 kkcalc transforms per new formula
and grid, cached) and the density change between candidates — the KK response matrix does not depend on either.

  fit_recipe(project, recipe, x_start)            → one global fit, χ² (float32 kernels, as the CMA-ES) and the vector
  density_profile(project, model, layer, rhos)    → χ²(ρ) at fixed formula, warm-started outward from the centre
  optimize_density(project, model, layer, lo, hi) → bounded Brent on that profile
  formula_scan(project, model, layer, formulas)   → χ² per candidate formula at a fixed density
  derive_composition_model(...)                   → saves a new recipe with the chosen formula / density
"""
import copy
import os
import time

import numpy as np


def _layer_peaks(recipe, layer):
    l = recipe.layer(layer)
    pk = l.optics and l.optics.get("peaks")
    if not pk or pk.get("reference") not in ("model", "composition"):
        raise ValueError(f"layer '{layer}' needs optics.peaks.reference='model' or 'composition' "
                         "(the composition changes the reference)")
    return pk


def with_composition(recipe, layer, formula=None, density=None):
    """Copy of `recipe` with the optics layer's kk formula / density replaced."""
    r = copy.deepcopy(recipe)
    pk = _layer_peaks(r, layer)
    if formula is not None:
        pk["kk"]["formula"] = str(formula)
    if density is not None:
        pk["kk"]["density"] = float(density)
    return r


def fit_recipe(project, recipe, x_start=None, popsize=500, gens=4000, seed=0, sigma=0.02, restarts=1, tol=1e-4,
               patience=5, log=None):
    """Global CMA-ES of a linked recipe in process (nothing is saved).  x_start: positional vector of the previous
    solution for the same recipe structure (None → the recipe's own start, sigma 0.1 unless given).
    → (x, chi2, info dict(n_global, param_names, generations, elapsed))."""
    from .gpu_global import FastGlobalFitness
    from .worker import global_cmaes
    t0 = time.time()
    g = project.build_global(recipe)
    x0 = np.array([q.value for q in g["global_objective"].varying_parameters()], float)
    if x_start is not None:
        if len(x_start) != len(x0):
            raise ValueError("x_start has a different length (recipe structure changed)")
        x0 = np.asarray(x_start, float)
    b = FastGlobalFitness(g)
    x, c, info = global_cmaes(b, x0, popsize, gens, seed=seed, tol=tol, patience=patience, n_restarts=restarts,
                              sigma_init=sigma, verbose=False)
    return x, float(c), {"n_global": b.n_global, "param_names": b.param_names, "generations": info["generations_run"],
                         "elapsed": time.time() - t0}


def fit_recipe_lm(project, recipe, x_start=None, max_nfev=80, jac_chunk=None, log=None):
    """Local on-device bounded Levenberg–Marquardt of a linked recipe from x_start (nothing is saved): the warm-started
    refit at a nearby density / formula.  float64 Parratt kernel, residuals of the same χ² as the CMA-ES objective.
    The compiled program has the problem's constants hoisted to arguments (`lm_fit`), so a new density / formula of the
    same structure is served from the persistent compile cache.  → (x, chi2, info dict(nfev, njev, status, elapsed))."""
    import numpy as np
    from .gpu_global import FastGlobalFitness
    from .lm import lm_fit
    t0 = time.time()
    g = project.build_global(recipe)
    x0 = np.array([q.value for q in g["global_objective"].varying_parameters()], float)
    if x_start is not None:
        if len(x_start) != len(x0):
            raise ValueError("x_start has a different length (recipe structure changed)")
        x0 = np.asarray(x_start, float)
    t1 = time.time()
    b = FastGlobalFitness(g)
    lb, ub = b.bounds[:, 0], b.bounds[:, 1]
    t2 = time.time()
    x, cost, nfev, status, njev, info = lm_fit(b.residual_jax(), x0, lb, ub, np.ones(len(x0), bool), max_nfev,
                                               jac_chunk=jac_chunk, sparse=False, stages=None)
    return x, 2.0 * float(cost), {"nfev": nfev, "njev": njev, "status": status, "n_global": b.n_global,
                                  "param_names": b.param_names, "elapsed": time.time() - t0,
                                  "t_build": t1 - t0, "t_fitness": t2 - t1, "t_lm": time.time() - t2}


def _fit_at(project, recipe, layer, formula, density, x_start, kw, log):
    r = with_composition(recipe, layer, formula, density)
    x, c, info = fit_recipe(project, r, x_start=x_start, **kw)
    if log:
        log(f"[composition] {formula} @ {density:.4f}: χ² {c:.6g} ({info['generations']} gens, {info['elapsed']:.0f} s)")
    return x, c


def density_profile(project, model, layer, rhos, formula=None, x_start=None, center=None, out_csv=None, log=print,
                    first_kw=None, **kw):
    """χ²(ρ) at a fixed formula.  The first density (`center`, default the middle of `rhos`) is fitted from x_start (or
    cold, with `first_kw`: sigma 0.1, 3 restarts); the others warm-started from the nearest fitted density, outward.
    → list of dict(rho, chi2, x) sorted by rho."""
    recipe = model if hasattr(model, "layer") else project.get_model(model)
    pk = _layer_peaks(recipe, layer)
    formula = formula or pk["kk"]["formula"]
    rhos = sorted(float(x) for x in rhos)
    c0 = min(rhos, key=lambda x: abs(x - (center if center is not None else rhos[len(rhos) // 2])))
    fk = dict(sigma=0.1, restarts=3, gens=10000) if x_start is None else {}
    fk.update(first_kw or {})
    res = {}
    res[c0] = _fit_at(project, recipe, layer, formula, c0, x_start, {**kw, **fk}, log)
    order = ([r for r in rhos if r > c0], [r for r in reversed(rhos) if r < c0])
    for side in order:
        prev = c0
        for r in side:
            res[r] = _fit_at(project, recipe, layer, formula, r, res[prev][0], kw, log)
            prev = r
    rows = [{"rho": r, "chi2": res[r][1], "x": res[r][0]} for r in rhos]
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w") as fh:
            fh.write("formula,rho,chi2\n")
            for row in rows:
                fh.write(f"{formula},{row['rho']:.5f},{row['chi2']:.6g}\n")
    return rows


def parabola_min(rhos, chi2, n=5):
    """Vertex and curvature of a parabola through the n points nearest the minimum → (rho_min, chi2_min, c2)."""
    rhos, chi2 = np.asarray(rhos, float), np.asarray(chi2, float)
    i = int(np.argmin(chi2))
    sel = np.argsort(abs(rhos - rhos[i]))[:n]
    c2, c1, c0 = np.polyfit(rhos[sel], chi2[sel], 2)
    if c2 <= 0:
        return float(rhos[i]), float(chi2[i]), float(c2)
    r = -c1 / (2 * c2)
    return float(r), float(c0 - c1 ** 2 / (4 * c2)), float(c2)


def formula_scan(project, model, layer, formulas, density=None, x_start=None, log=print, out_csv=None, **kw):
    """χ² for each candidate formula at one density, warm-started from x_start (the assumed-composition solution).
    → list of dict(formula, chi2, x) sorted by χ²."""
    recipe = model if hasattr(model, "layer") else project.get_model(model)
    pk = _layer_peaks(recipe, layer)
    d = density if density is not None else pk["kk"]["density"]
    rows = []
    for f in formulas:
        try:
            x, c = _fit_at(project, recipe, layer, f, d, x_start, kw, log)
        except Exception as e:                                   # bad formula / kkcalc failure: report, continue
            log(f"[composition] {f}: FAILED ({type(e).__name__}: {e})")
            continue
        rows.append({"formula": f, "chi2": c, "x": x})
    rows.sort(key=lambda r: r["chi2"])
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w") as fh:
            fh.write("formula,rho,chi2\n")
            for r in rows:
                fh.write(f"{r['formula']},{d:.5f},{r['chi2']:.6g}\n")
    return rows


def derive_composition_model(project, parent, layer, new_name, formula, density, description="", **kw):
    """Save `parent` with the optics layer's kk formula / density set (same seed as the parent)."""
    p = project.get_model(parent)
    pk = copy.deepcopy(_layer_peaks(p, layer))
    pk["kk"] = {"formula": formula, "density": float(density)}
    o = copy.deepcopy(p.layer(layer).optics)
    o["peaks"] = pk
    return project.derive(parent, new_name, [{"op": "set_layer", "layer": layer, "optics": o}],
                          description=description or f"{parent} with {layer} composition {formula} @ {density:.4f}",
                          overwrite=True, **kw)


def report_composition(project, model, layer, values=None):
    """Fitted composition of a free-composition layer: from the stored best fit of `model` (or `values`, {parameter name: value}).
    → dict(counts {El: n}, density, formula, mass_fraction {El: w}, carbon_ratio r_C)."""
    from .optics import free_composition_values, free_carbon_ratio
    import kkcalc.data as kd
    recipe = project.get_model(model) if isinstance(model, str) else model
    pk = recipe.layer(layer).optics["peaks"]
    if not pk.get("composition"):
        raise ValueError(f"layer '{layer}' has no free composition (optics.peaks.composition)")
    if values is None:
        from . import analysis as A
        pt = A.param_table(project.h5_path, project.sample_name, [recipe.name])
        pt = pt[pt.energy == pt.energy.min()]
        values = dict(zip(pt.param, pt.value))
    counts, rho = free_composition_values(pk, values, layer)
    mass = {el: n * float(kd.calculate_FormulaMass(kd.ParseChemicalFormula(el))) for el, n in counts.items()}
    tot = sum(mass.values())
    return {"counts": counts, "density": rho, "formula": "".join(f"{el}{n:.2f}".rstrip("0").rstrip(".") for el, n in counts.items()),
            "mass_fraction": {el: m / tot for el, m in mass.items()}, "carbon_ratio": free_carbon_ratio(pk, values, layer)}
