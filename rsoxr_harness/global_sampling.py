"""
global_sampling.py
------------------
NUTS (BlackJAX) and nested sampling (JAXNS) of an energy-LINKED recipe, in one parameter space over all energies,
built on `FastGlobalFitness.residual_jax` — the same differentiable float64 residual the on-device LM uses.

This is a pathway ADJACENT to the per-energy samplers (`gpu_mcmc.BlackjaxSampler`, `gpu_nested_sampler`), which are
untouched and keep serving the plain sld-by-sld models.  Those build their forward model from the linear
parameter map of a refnx Objective (`_build_param_map`) and refuse layers whose optical constants are computed from a
building block (exact peaks, composition); here the forward model is the recipe's own scatter + Parratt kernel, so the
sampled parameters can be anything the global fit varies: peak heights / positions / widths, shift, density, atom
counts, thicknesses, roughnesses, scale, background.

Likelihood: log L(x) = −½ Σ r(x)², r the error-weighted (log10 R) residuals of the CMA-ES objective.  With
``normalize=True`` each energy's χ² is divided by its number of points (the harness default for the per-energy
samplers, so the posterior is tempered by n_q; see the `normalize` note in the rsoxr-fit skill).  Priors: uniform within
the parameter bounds.  NUTS runs in logit-transformed coordinates with the Jacobian, as the per-energy sampler does.

Results use the same containers as the per-energy samplers (`MCMCSamples`, `NestedSamplingResult`) and the same
`Plotting_Refl.save_mcmc / save_jaxns` files, stored under ``Uncertainty/<sample>/<model>/<method>_global.npz``.
"""
import os
import time

import numpy as np


# ---------------------------------------------------------------------------
# the problem: a linked recipe at its best fit
# ---------------------------------------------------------------------------

def load_best_global(project, model, criteria="best", h5=None, sample=None, check=True):
    """Linked recipe at its stored best fit → (global dict, x (n_global,), info dict).

    The global objective is rebuilt from the recipe and every energy's stored parameter values are injected by exact
    name (shared parameters are one object, so they carry the one fitted value); the recomputed total χ² must reproduce the
    stored one."""
    import h5py
    from .analysis import _pick_run, param_table
    from .project import ProjectError
    recipe = model if hasattr(model, "layer") or hasattr(model, "links") else project.get_model(model)
    name = recipe.name
    h5 = h5 or project.h5_path
    sample = sample or project.sample_name
    if not os.path.exists(h5):
        raise ProjectError(f"no fits yet ({h5} missing)")
    g = project.build_global(recipe)
    elist = g["energy_list"]
    runs, stored = {}, 0.0
    with h5py.File(h5, "r") as f:
        for e in elist:
            path = f"{sample}/{float(e)}/{name}"
            if path not in f:
                raise ProjectError(f"{name} has no fit at {e:g} eV in {h5}")
            r = _pick_run(f[path], criteria)
            if r is None:
                raise ProjectError(f"{name} {e:g} eV: no run matches criteria '{criteria}'")
            runs[e] = r
            rg = f[f"{path}/{r}"]
            rh = rg.attrs.get("recipe_hash")
            if rh is not None and rh != recipe.physics_hash():
                raise ProjectError(f"{name} {e:g} eV {r} was fitted with a different recipe (hash {rh})")
            stored += float(rg.attrs["chi_sq_final"])
    pt = param_table(h5, sample, [name], criteria, energies=elist)
    for e, obj in zip(elist, g["objectives"]):
        vals = pt[pt.energy == e].set_index("param")["value"]
        for p in obj.parameters.flattened():
            if p.name in vals.index and p.constraint is None:
                p.value = float(vals[p.name])
    gobj = g["global_objective"]
    x0 = np.array([q.value for q in gobj.varying_parameters()], float)
    chi = float(sum(o.chisqr() for o in g["objectives"]))
    if check and not np.isclose(chi, stored, rtol=1e-6):
        raise ProjectError(f"{name}: rebuilt global χ² {chi:.6g} does not reproduce the stored {stored:.6g} "
                           f"({', '.join(sorted(set(runs.values())))})")
    return g, x0, {"runs": runs, "chi2": chi, "h5": h5, "sample": sample, "criteria": criteria,
                   "recipe_hash": recipe.physics_hash()}


class GlobalProblem:
    """Differentiable log-likelihood of a linked recipe: `log_like(x)` (jax, x in bounded space), bounds, names, start."""

    def __init__(self, g, x0, normalize=True, f32=False, info=None):
        import jax.numpy as jnp
        from .gpu_global import FastGlobalFitness
        self.g = g
        self.info = info or {}
        self.normalize = bool(normalize)
        self.builder = FastGlobalFitness(g, f32=f32)
        b = self.builder
        self.names = list(b.param_names)
        self.lb, self.ub = b.bounds[:, 0].copy(), b.bounds[:, 1].copy()
        self.x0 = np.asarray(x0, float)
        self.n = len(self.x0)
        self.residual = b.residual_jax()
        nq = np.asarray(b.mb._mask_gpu).sum(axis=1)
        self.n_q = nq
        self._w = jnp.asarray(1.0 / np.sqrt(np.maximum(nq, 1)))[:, None] if self.normalize else None
        self.n_energies = len(nq)

    def weighted_residual(self, x):
        r = self.residual(x)
        if self._w is not None:
            r = (r.reshape(self.n_energies, -1) * self._w).reshape(-1)
        return r

    def log_like(self, x):
        import jax.numpy as jnp
        r = self.weighted_residual(x)
        return -0.5 * jnp.sum(r * r)

    def chi2(self, x=None):
        """Σ r² (weighted as sampled) at x (default the start) — host float."""
        import jax.numpy as jnp
        r = self.weighted_residual(jnp.asarray(self.x0 if x is None else x, dtype=jnp.float64))
        return float(jnp.sum(r * r))

    def unique_prior_names(self):
        seen, out = {}, []
        for n in self.names:
            if n in seen:
                seen[n] += 1
                out.append(f"{n}_{seen[n]}")
            else:
                seen[n] = 0
                out.append(n)
        return out


def make_problem(project, model, normalize=True, criteria="best", h5=None, sample=None, f32=False):
    g, x0, info = load_best_global(project, model, criteria=criteria, h5=h5, sample=sample)
    return GlobalProblem(g, x0, normalize=normalize, f32=f32, info=info)


# ---------------------------------------------------------------------------
# NUTS
# ---------------------------------------------------------------------------

def _dense_class():
    import blackjax
    import jax
    import jax.numpy as jnp
    import gpu_mcmc as M

    class _DenseWarmup(M.BlackjaxSampler):
        """BlackjaxSampler whose NUTS adaptation learns a DENSE inverse mass matrix (the linked posterior has strong
        correlations — composition / density / peak heights — that a diagonal one cannot remove)."""
        dense_mass = True

        def warmup(self, n_steps=1000, initial_position=None, verbose=True):
            y0 = jnp.array(initial_position, dtype=jnp.float64) if initial_position is not None else self._y_init
            self._master_key, k = jax.random.split(self._master_key)
            w = blackjax.window_adaptation(blackjax.nuts, self.log_prob_fn, is_mass_matrix_diagonal=not self.dense_mass,
                                           target_acceptance_rate=0.80, progress_bar=False)
            (state, params), _ = w.run(k, y0, num_steps=n_steps)
            self._adapted_params, self._adapted_state = params, state
            if verbose:
                imm = np.asarray(params["inverse_mass_matrix"])
                print(f"[NUTS warmup] step_size={float(params['step_size']):.5f}, inv_mass_matrix "
                      f"{'dense' if imm.ndim == 2 else 'diag'} (diag ∈ [{np.diag(imm).min() if imm.ndim == 2 else imm.min():.3g}, "
                      f"{np.diag(imm).max() if imm.ndim == 2 else imm.max():.3g}])", flush=True)
            return self
    return _DenseWarmup


def _make_sampler(problem, n_chains, seed, sampler="nuts", dense_mass=True):
    """A `gpu_mcmc.BlackjaxSampler` whose forward model is `problem` (its __init__, which needs a refnx Objective with a linear
    parameter map, is bypassed): warmup(), sample() and gpu_mcmc_converge(_sampler_obj=…) then work unchanged."""
    import warnings
    import jax
    import jax.numpy as jnp
    import gpu_mcmc as M
    cls = _dense_class() if dense_mass else M.BlackjaxSampler
    s = cls.__new__(cls)
    s.dense_mass = dense_mass
    s.sampler_name = sampler
    s.n_chains = n_chains
    s._master_key = jax.random.PRNGKey(seed)
    s.free_params = None
    s.n_free = problem.n
    s.param_names = list(problem.names)
    if not np.all(problem.ub > problem.lb):
        raise ValueError("all parameter upper bounds must exceed their lower bounds")
    s._lb = jnp.asarray(problem.lb, dtype=jnp.float64)
    s._ub = jnp.asarray(problem.ub, dtype=jnp.float64)
    span = problem.ub - problem.lb
    out = [problem.names[i] for i in range(problem.n)
           if problem.x0[i] <= problem.lb[i] + 1e-6 * span[i] or problem.x0[i] >= problem.ub[i] - 1e-6 * span[i]]
    if out:
        warnings.warn(f"parameters at / outside their bounds are moved to the interior before sampling: {out}", stacklevel=2)
    x_in = np.clip(problem.x0, problem.lb + 1e-10 * span, problem.ub - 1e-10 * span)
    s._y_init = M._bounded_to_unconstrained(jnp.asarray(x_in), s._lb, s._ub)
    big = [problem.names[i] for i in range(problem.n) if abs(float(s._y_init[i])) > 5.0]
    if big:
        print(f"[global NUTS] warning: start within ~0.7% of a bound for {big} (logit |y| > 5)", flush=True)
    lb, ub, ll = s._lb, s._ub, problem.log_like

    def log_prob(y):
        u = jax.nn.sigmoid(y)
        x = lb + u * (ub - lb)
        return ll(x) + jnp.sum(jnp.log(u * (1.0 - u) * (ub - lb)))
    s.log_prob_fn = log_prob
    s._adapted_params = None
    s._adapted_state = None
    return s


def run_global_nuts(problem, n_chains=4, n_warmup=500, samples_per_chunk=200, min_samples=500, max_samples=5000,
                    rhat_threshold=1.05, ess_min=200, seed=0, progress=True, dense_mass=True):
    """NUTS on the linked recipe until R-hat / ESS converge (as `gpu_mcmc.gpu_mcmc_converge`) → MCMCSamples
    (+ .converged, .total_samples)."""
    import gpu_mcmc as M
    s = _make_sampler(problem, n_chains, seed, dense_mass=dense_mass)
    res = M.gpu_mcmc_converge(sampler="nuts", n_chains=n_chains, n_warmup=n_warmup, samples_per_chunk=samples_per_chunk,
                              min_samples=min_samples, max_samples=max_samples, rhat_threshold=rhat_threshold,
                              ess_min=ess_min, seed=seed, progress=progress, _sampler_obj=s)
    return res


# ---------------------------------------------------------------------------
# JAXNS
# ---------------------------------------------------------------------------

def run_global_jaxns(problem, max_samples=100_000, num_live_points=500, seed=0, difficult_model=False,
                     n_posterior_samples=2000, parallel_chunk=0, verbose=True):
    """Nested sampling of the linked recipe (uniform priors on the bounds) → gpu_nested_sampler.NestedSamplingResult."""
    import jax
    import jax.numpy as jnp
    from jaxns import Prior, Model, NestedSampler
    from jaxns.utils import resample
    import tensorflow_probability.substrates.jax as tfp
    import gpu_nested_sampler as N

    lb = [float(v) for v in problem.lb]
    ub = [float(v) for v in problem.ub]
    prior_names = problem.unique_prior_names()
    ll = problem.log_like

    def prior_model():
        ps = []
        for i, nm in enumerate(prior_names):
            p = yield Prior(tfp.distributions.Uniform(low=jnp.float64(lb[i]), high=jnp.float64(ub[i])), name=nm)
            ps.append(p)
        return jnp.stack(ps)

    model = Model(prior_model=prior_model, log_likelihood=ll)
    ns = NestedSampler(model, max_samples=max_samples, num_live_points=num_live_points,
                       difficult_model=difficult_model, verbose=verbose, devices=[jax.devices()[0]])
    t0 = time.perf_counter()
    with N._parallel_shell_points(parallel_chunk):
        reason, state = ns(jax.random.PRNGKey(seed))
        results = ns.to_results(reason, state)
    elapsed = time.perf_counter() - t0
    ps = resample(jax.random.PRNGKey(seed + 1), results.samples, results.log_dp_mean, S=n_posterior_samples, replace=True)
    ls = resample(jax.random.PRNGKey(seed + 2), results.log_L_samples, results.log_dp_mean, S=n_posterior_samples,
                  replace=True)
    arr = (np.stack([np.asarray(ps[n]) for n in prior_names], axis=-1) if isinstance(ps, dict) else np.asarray(ps))
    return N.NestedSamplingResult(
        log_Z_mean=float(results.log_Z_mean), log_Z_std=float(results.log_Z_uncert), ESS=float(results.ESS),
        H_mean=float(results.H_mean), samples=arr, log_L_samples=np.asarray(ls),
        posterior_mean=arr.mean(0), posterior_std=arr.std(0), posterior_median=np.median(arr, 0),
        param_names=list(problem.names), run_seconds=elapsed,
        total_likelihood_evaluations=int(results.total_num_likelihood_evaluations))


# ---------------------------------------------------------------------------
# derived quantities
# ---------------------------------------------------------------------------

def composition_samples(project, model, samples, names, layer=None, max_draws=2000, seed=0):
    """Posterior draws of the free-composition layer → dict(formula-free columns: n:<El>, rho, wt_<El>, carbon_ratio).
    `samples` (N, n_global) in bounded space with `names` as the columns.  Uses `composition.report_composition`."""
    from . import composition as C
    recipe = project.get_model(model) if isinstance(model, str) else model
    flat = np.asarray(samples).reshape(-1, np.asarray(samples).shape[-1])
    rng = np.random.default_rng(seed)
    if len(flat) > max_draws:
        flat = flat[rng.choice(len(flat), max_draws, replace=False)]
    rows = [C.report_composition(project, recipe, layer, values=dict(zip(names, row))) for row in flat]
    return rows
