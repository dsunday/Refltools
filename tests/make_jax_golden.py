"""
Generate tests/golden/jax_kernel_golden.npz — frozen reference numbers for
tests/test_jax_kernels.py.

Run this ONCE, on the code you want to be the reference (it was run on the
`JAX` branch of the refnx fork before the fast-kernel work began).  It needs the
real Brewer8 harness projects, which live on this machine only; test_jax_kernels
skips the golden tests if the file or projects are missing.

What is stored, per case (a real model at a few energies):
  * parameter vectors x  (n_energy, n_vec, n_free): the model's start point
    followed by uniform draws inside each parameter's bounds (fixed RNG)
  * chi2_refnx   — refnx's own CPU chisqr() at every vector, using refnx's pointwise
                   Gauss-Legendre smearing (INDEPENDENT of JAX: primary reference)
  * chi2_refnx_const — same but refnx's constant-dq/q fast smearing (info only; differs
                   from the GPU by up to ~0.5% because that approximation is cruder)
  * chi2_jax64 / chi2_jax32 — the JAX fused kernels' values (frozen)
  * curve        — refnx CPU smeared model R(q) at the start point
  * lp, grad     — BlackJAX log-prob and its gradient at 3 unconstrained points
  * cma_*        — short fixed-seed f32 CMA-ES result (statistical reference)
"""
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, "/homes/dfs1/Refltools")

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

B8 = "/homes/dfs1/Reflectivity/Brewer/Nov2025/Brewer8_Fit_NB"
CASES = {
    "oxy_A3ut": dict(project=f"{B8}/Harness_Brewer8_Oxygen_Tracks", model="ModelA3ut",
                     energies=[500.0, 532.0, 538.0]),
    "carb_A2nut": dict(project=f"{B8}/Harness_Brewer8_Carbon_Tracks", model="ModelA2nut",
                       energies=[285.0, 288.0, 310.0]),
}
N_VEC = 24
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "jax_kernel_golden.npz")


def build_case(spec):
    from rsoxr_harness import FitProject
    p = FitProject.open(spec["project"])
    r = p.build_objectives(spec["model"], energies=spec["energies"])
    objs = r["objectives"]
    return {e: objs[e] for e in sorted(objs)}


def vectors(objs, seed):
    from gpu_reflect import extract_free_params, get_bounds_array
    rng = np.random.default_rng(seed)
    X = []
    for e in sorted(objs):
        fp = extract_free_params(objs[e])
        b = get_bounds_array(fp)
        x0 = np.clip([p.value for p in fp], b[:, 0], b[:, 1])
        X.append(np.vstack([x0, rng.uniform(b[:, 0], b[:, 1], size=(N_VEC - 1, len(fp)))]))
    return np.stack(X)  # (E, N, n_free)


def refnx_chi2(objs, X, pointwise=True):
    """refnx CPU chi2 at every vector.

    pointwise=True : explicit per-point FWHM dq (q * dq%/100) through refnx's C
        pointwise Gauss-Legendre smearing — mathematically the same integral the
        GPU code evaluates, so this is the primary reference (agrees with the JAX
        kernel to ~1e-13).
    pointwise=False: the objective as the harness uses it (constant dq/q), which
        refnx evaluates with a fast log-grid convolution + spline.  That is a
        cruder approximation (up to ~1% off a converged integral at fringes, vs
        0.16% for GL17), so it differs from the GPU chi2 by up to ~0.5%; stored
        for information only.
    """
    from gpu_reflect import extract_free_params, _detect_objective_fitness_mode
    out = np.zeros(X.shape[:2])
    for i, e in enumerate(sorted(objs)):
        o = objs[e]
        fp = extract_free_params(o)
        if pointwise:
            _, dqf, _ = _detect_objective_fitness_mode(o)
            old = o.data.x_err
            o.data.x_err = dqf
        for j in range(X.shape[1]):
            for p, v in zip(fp, X[i, j]):
                p.value = float(v)
            out[i, j] = o.chisqr()
        for p, v in zip(fp, X[i, 0]):
            p.value = float(v)
        if pointwise:
            o.data.x_err = old
    return out


def main():
    from gpu_reflect import ModelsBatchBuilder, extract_free_params
    from gpu_sweep_optimizer import gpu_fit_models_cmaes
    from gpu_mcmc import BlackjaxSampler
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    store = {}
    for ci, (name, spec) in enumerate(CASES.items()):
        print(f"== {name}", flush=True)
        objs = build_case(spec)
        E = sorted(objs)
        X = vectors(objs, seed=1234 + ci)
        store[f"{name}/energies"] = np.array(E)
        store[f"{name}/x"] = X
        store[f"{name}/chi2_refnx"] = refnx_chi2(objs, X, pointwise=True)
        store[f"{name}/chi2_refnx_const"] = refnx_chi2(objs, X, pointwise=False)  # info only
        store[f"{name}/param_names"] = np.array([p.name for p in extract_free_params(objs[E[0]])])
        # make sure objectives sit at their start vector (refnx_chi2 restores it)
        store[f"{name}/curve_q"] = np.array([objs[e].data.x for e in E], dtype=object)
        from gpu_reflect import _detect_objective_fitness_mode
        store[f"{name}/curve"] = np.array(
            [np.asarray(objs[e].model(objs[e].data.x, x_err=_detect_objective_fitness_mode(objs[e])[1]))
             for e in E], dtype=object)   # refnx pointwise GL17 smeared R(q) at the start vector

        for tag, f32 in (("chi2_jax64", False), ("chi2_jax32", True)):
            b = ModelsBatchBuilder(objs, E, use_f32_abeles=f32)
            store[f"{name}/{tag}"] = np.array(b.fitness_jax(jnp.asarray(X)))
        # unsmeared/unlogged builders are covered by synthetic tests, not here

        # BlackJAX log-prob + gradient at 3 unconstrained points per energy
        lps, grads, ys = [], [], []
        for e in E:
            s = BlackjaxSampler(objs[e], n_chains=1, seed=0)
            y0 = np.asarray(s._y_init)
            rng = np.random.default_rng(99)
            Y = np.vstack([y0, y0 + 0.3 * rng.standard_normal((2, y0.size))])
            vg = jax.jit(jax.vmap(jax.value_and_grad(s.log_prob_fn)))
            v, g = vg(jnp.asarray(Y))
            ys.append(Y); lps.append(np.asarray(v)); grads.append(np.asarray(g))
        store[f"{name}/lp_y"] = np.stack(ys)
        store[f"{name}/lp"] = np.stack(lps)
        store[f"{name}/lp_grad"] = np.stack(grads)

        # short fixed-seed f32 CMA-ES
        t = time.perf_counter()
        r = gpu_fit_models_cmaes(objs, E, popsize=128, n_generations=150, seed=3, tol=0,
                                 check_every=10)
        store[f"{name}/cma_chi2"] = np.array([r["best_chisqr"][e] for e in E])
        store[f"{name}/cma_start_chi2"] = store[f"{name}/chi2_jax64"][:, 0]
        store[f"{name}/cma_seconds"] = np.array(time.perf_counter() - t)
        print("  cma chi2:", store[f"{name}/cma_chi2"], " start:", store[f"{name}/cma_start_chi2"], flush=True)

        rel = np.abs(store[f"{name}/chi2_jax64"] - store[f"{name}/chi2_refnx"]) / store[f"{name}/chi2_refnx"]
        print(f"  jax64 vs refnx CPU chi2: max rel diff {rel.max():.2e}")
        rel32 = np.abs(store[f"{name}/chi2_jax32"] - store[f"{name}/chi2_refnx"]) / store[f"{name}/chi2_refnx"]
        print(f"  jax32 vs refnx CPU chi2: max rel diff {rel32.max():.2e}")
    np.savez_compressed(OUT, **store)
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "kB")


if __name__ == "__main__":
    main()
