"""
Numerical regression tests for the GPU/JAX reflectivity path in Refltools:
gpu_reflect (fused chi², batch builders), gpu_mcmc (BlackJAX log-prob + gradient),
gpu_nested_sampler (JAXNS likelihood) and gpu_sweep_optimizer (CMA-ES).

Purpose: make sure kernel/engine rewrites return the same numbers.  The reference
is refnx's own CPU chi² (compiled C Abeles kernel) wherever possible, so a test
cannot pass merely because old and new JAX code share a bug.  Plus a golden file
(tests/golden/jax_kernel_golden.npz, made by make_jax_golden.py from real Brewer8
oxygen/carbon models BEFORE the kernel work started) that freezes real-data χ²,
gradients, and a short CMA-ES result.

Run (no pytest in the refnxlocal env):
    CUDA_VISIBLE_DEVICES=<free gpu> python tests/test_jax_kernels.py

Smeared references use explicit per-point FWHM dq (x_err), which refnx evaluates
with the same pointwise Gauss-Legendre integral as the GPU code.  The harness's
default constant-dq/q objectives are NOT a valid exact reference: refnx evaluates
those with a cruder log-grid convolution that differs by up to ~0.5% in chi².
"""
import os
import sys
import time
import traceback

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from refnx.analysis import Objective, Transform, Parameter, GlobalObjective
from refnx.dataset import Data1D
from refnx.reflect import SLD, ReflectModel
from refnx.reflect import _creflect as _c

import gpu_reflect as G

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden", "jax_kernel_golden.npz")

# tolerances (relative on chi² unless stated)
TOL_F64 = 1e-8        # measured ~5e-10 on real data
TOL_F32 = 2e-4        # measured ~5e-6 on real data, a bit more on tiny-chi² synthetics
TOL_GRAD = 1e-6       # normwise relative gradient error, f64
KNOWN_FITNESS_JAX_NORMALIZE_BUG = set()   # (log, smear) combos with a known fitness_jax normalize bug; fixed
CMA_WORSE = 1.05      # a new CMA-ES run may be at most 5 % worse than golden (per energy)


# ---------------------------------------------------------------------------
# synthetic objectives with a refnx-exact reference
# ---------------------------------------------------------------------------
def make_objective(nq, seed, n_inner=4, log=True, smear=True, shared=None, snr=30.0):
    """
    air | n_inner layers | Si, soft-X-ray-like magnitudes.  Free: every layer's
    thick / sld / isld / rough, plus scale and bkg.  Data are generated from a
    perturbed model so chi² is O(10-1000).
    smear=True  -> pointwise dq/q = 3 % supplied as data x_err (exact reference)
    smear=False -> no resolution.
    shared      -> {layer index: Parameter} thickness Parameters to reuse (global fits)
    """
    rng = np.random.default_rng(seed)
    q = np.geomspace(0.004, 0.14, nq)
    air = SLD(0 + 0j, name="air")
    layers = []
    for i in range(n_inner):
        m = SLD(complex(rng.uniform(2, 12), rng.uniform(0.5, 4)), name=f"m{i}")
        sl = m(rng.uniform(30, 500), rng.uniform(1, 10))
        if shared and i in shared:
            sl.thick = shared[i]
        sl.thick.setp(vary=True, bounds=(sl.thick.value * 0.5, sl.thick.value * 1.5))
        sl.sld.real.setp(vary=True, bounds=(0, 16))
        sl.sld.imag.setp(vary=True, bounds=(0.1, 6))
        sl.rough.setp(vary=True, bounds=(0.5, 20))
        layers.append(sl)
    sub = SLD(complex(17, 5), name="si")(0, 5)
    s = air(0, 0)
    for sl in layers:
        s = s | sl
    s = s | sub
    model = ReflectModel(s, scale=1.0, bkg=1e-7, dq=0.0, dq_type="pointwise")
    model.scale.setp(vary=True, bounds=(0.5, 1.5))
    model.bkg.setp(vary=True, bounds=(1e-9, 1e-5))
    x_err = q * 0.03 if smear else None
    y0 = model(q, x_err=x_err)
    y = y0 * (1 + rng.standard_normal(nq) / snr)
    y = np.abs(y) + 1e-9
    y_err = y / snr
    data = Data1D(data=(q, y, y_err, x_err if smear else None)) if smear else Data1D(data=(q, y, y_err))
    return Objective(model, data, transform=Transform("logY") if log else None)


def free_params(o):
    return G.extract_free_params(o)


def random_vectors(o, n, seed):
    b = G.get_bounds_array(free_params(o))
    rng = np.random.default_rng(seed)
    return rng.uniform(b[:, 0], b[:, 1], size=(n, len(b)))


def refnx_chi2(o, X):
    """refnx CPU chi² at each row of X (restores parameters)."""
    fp = free_params(o)
    saved = [p.value for p in fp]
    out = []
    for x in X:
        for p, v in zip(fp, x):
            p.value = float(v)
        out.append(o.chisqr())
    for p, v in zip(fp, saved):
        p.value = v
    return np.array(out)


def relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))


def assert_close(a, b, tol, label):
    e = relerr(a, b)
    assert e < tol, f"{label}: max rel err {e:.3e} >= {tol:.1e}"


# ---------------------------------------------------------------------------
# 1. low-level batched kernels vs the compiled C kernel
# ---------------------------------------------------------------------------
def test_batched_reflectivity_vs_c():
    o = make_objective(70, 1, n_inner=5, smear=False)
    X = random_vectors(o, 12, 0)
    q = o.data.x
    fp = free_params(o)
    layers, scale, bkg = [], [], []
    for x in X:
        for p, v in zip(fp, x):
            p.value = float(v)
        l, s, b = G.get_slabs_scale_bkg(o)
        layers.append(l); scale.append(s); bkg.append(b)
    ref = np.stack([_c.abeles(q, l, scale=s, bkg=b) for l, s, b in zip(layers, scale, bkg)])
    got = G.batched_reflectivity_gpu(q, np.stack(layers), np.array(scale), np.array(bkg))
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-14)


def test_f32_kernel_vs_f64():
    """complex64 Abeles (used for CMA-ES search): R accurate to ~1e-4 in log10 space
    and population ranking preserved."""
    o = make_objective(100, 2, n_inner=6, smear=False)
    X = random_vectors(o, 300, 1)
    fp = free_params(o)
    L = []
    for x in X:
        for p, v in zip(fp, x):
            p.value = float(v)
        L.append(G.get_slabs_scale_bkg(o)[0])
    L = jnp.asarray(np.stack(L))
    q = jnp.asarray(o.data.x)
    r64 = np.asarray(jax.vmap(lambda l: G._jabeles_pos(q, l, 1.0, 0.0))(L))
    r32 = np.asarray(jax.vmap(lambda l: G._jabeles_f32_pos(q, l, 1.0, 0.0))(L))
    m = r64 > 1e-10          # f32 cannot resolve below ~1e-7 of the specular maximum anyway
    dlog = np.abs(np.log10(r32[m]) - np.log10(r64[m]))
    assert dlog.max() < 2e-3, f"f32 R off by {dlog.max():.2e} decades"
    assert np.median(dlog) < 1e-5, f"median {np.median(dlog):.2e}"


# ---------------------------------------------------------------------------
# 2. fused chi² (ModelsBatchBuilder) vs refnx CPU, all four variants, f64 + f32
# ---------------------------------------------------------------------------
def _two_energy_objs(log, smear, nq=(60, 85), n_inner=4, seed=10):
    """two 'energies' with different n_q (exercises padding) and the same free layout"""
    return {float(300 + i): make_objective(n, seed + i, n_inner=n_inner, log=log, smear=smear)
            for i, n in enumerate(nq)}


def test_models_batch_builder_vs_refnx():
    for log in (True, False):
        for smear in (True, False):
            objs = _two_energy_objs(log, smear)
            E = sorted(objs)
            # same free-parameter layout; each energy has its own data & values
            X = np.stack([random_vectors(objs[e], 9, 100 + i) for i, e in enumerate(E)])
            ref = np.stack([refnx_chi2(objs[e], X[i]) for i, e in enumerate(E)])
            for f32, tol in ((False, TOL_F64), (True, TOL_F32)):
                b = G.ModelsBatchBuilder(objs, E, use_f32_abeles=f32)
                got = np.asarray(b.fitness_jax(jnp.asarray(X)))
                assert_close(got, ref, tol, f"ModelsBatchBuilder log={log} smear={smear} f32={f32}")
                # the NumPy-facing path must equal the all-JAX path exactly
                np.testing.assert_allclose(b.fitness(X), got, rtol=1e-12, atol=0,
                                           err_msg="fitness vs fitness_jax")
            # normalize_by_n_q divides each energy's chi² by its n_q
            b = G.ModelsBatchBuilder(objs, E, use_f32_abeles=False, normalize_by_n_q=True)
            nq = np.array([len(objs[e].data.x) for e in E])[:, None]
            assert_close(b.fitness(X), ref / nq, TOL_F64, f"normalize (fitness) log={log} smear={smear}")
            got = np.asarray(b.fitness_jax(jnp.asarray(X)))
            ok = relerr(got, ref / nq) < TOL_F64
            if (log, smear) in KNOWN_FITNESS_JAX_NORMALIZE_BUG:
                # KNOWN BUG in the pre-existing code (not introduced by any rewrite):
                # the smeared+logY branch of fitness_jax returns before the n_q division.
                # If this starts passing, the bug was fixed: remove it from the set.
                assert not ok, "fitness_jax normalize bug appears fixed -> empty KNOWN_FITNESS_JAX_NORMALIZE_BUG"
            else:
                assert ok, f"fitness_jax normalize log={log} smear={smear}"


def test_batched_chi2_helpers_vs_refnx():
    # unsmeared, linear
    o = make_objective(70, 3, n_inner=3, log=False, smear=False)
    X = random_vectors(o, 10, 5)
    fp = free_params(o)
    L, S, B = [], [], []
    for x in X:
        for p, v in zip(fp, x):
            p.value = float(v)
        l, s, b = G.get_slabs_scale_bkg(o)
        L.append(l); S.append(s); B.append(b)
    L, S, B = np.stack(L), np.array(S), np.array(B)
    q, y, ye = G.objective_data(o)
    assert_close(G.batched_chisqr_gpu(q, y, ye, L, S, B), refnx_chi2(o, X), TOL_F64, "batched_chisqr_gpu")
    # unsmeared, log
    o = make_objective(70, 3, n_inner=3, log=True, smear=False)
    q, y, ye = G.objective_data(o)
    yl, yel = np.log10(y), np.abs(ye / (y * np.log(10)))
    assert_close(G.batched_chisqr_log_gpu(q, yl, yel, L, S, B), refnx_chi2(o, X), TOL_F64,
                 "batched_chisqr_log_gpu")
    # smeared, log
    o = make_objective(70, 3, n_inner=3, log=True, smear=True)
    q, y, ye = G.objective_data(o)
    yl, yel = np.log10(y), np.abs(ye / (y * np.log(10)))
    _, dqf, qo = G._detect_objective_fitness_mode(o)
    qq, cw = G.compute_smear_params(q, dqf, qo)
    assert_close(G.batched_smeared_chisqr_log_gpu(qq, cw, yl, yel, L, S, B), refnx_chi2(o, X),
                 TOL_F64, "batched_smeared_chisqr_log_gpu")


def test_sweep_batch_builder_vs_refnx():
    o = make_objective(80, 4, n_inner=4, log=True, smear=True)
    names = [p.name for p in free_params(o)]
    swept = names[0]
    vals = np.array([60.0, 90.0, 120.0])
    sb = G.SweepBatchBuilder(o, swept, vals)
    fp = free_params(o)
    b = G.get_bounds_array(fp)[1:]
    pop = np.random.default_rng(0).uniform(b[:, 0], b[:, 1], size=(len(vals), 6, len(b)))
    got = sb.fitness(pop)
    ref = np.zeros_like(got)
    for i, v in enumerate(vals):
        for j in range(pop.shape[1]):
            X = np.concatenate([[v], pop[i, j]])[None]
            ref[i, j] = refnx_chi2(o, X)[0]
    assert_close(got, ref, TOL_F64, "SweepBatchBuilder")


# ---------------------------------------------------------------------------
# 3. BlackJAX log-prob / gradient and JAXNS likelihood
# ---------------------------------------------------------------------------
def _logjac(y, lb, ub):
    s = jax.nn.sigmoid(y)
    return float(jnp.sum(jnp.log(s * (1 - s) * (ub - lb))))


def test_blackjax_log_prob_and_gradient():
    from gpu_mcmc import BlackjaxSampler
    for log, smear in ((True, True), (False, False)):
        o = make_objective(75, 6, n_inner=4, log=log, smear=smear)
        s = BlackjaxSampler(o, n_chains=1, seed=0)
        rng = np.random.default_rng(7)
        for _ in range(3):
            y = s._y_init + 0.5 * rng.standard_normal(s._y_init.shape)
            theta = np.asarray(s._lb + jax.nn.sigmoid(y) * (s._ub - s._lb))
            want = -0.5 * refnx_chi2(o, theta[None])[0] + _logjac(y, s._lb, s._ub)
            got = float(s.log_prob_fn(y))
            assert abs(got - want) <= TOL_F64 * abs(want), f"log_prob {got} vs {want}"
            # gradient vs central finite differences along random directions
            v, g = jax.value_and_grad(s.log_prob_fn)(y)
            g = np.asarray(g)
            for _ in range(4):
                d = rng.standard_normal(g.shape)
                d /= np.linalg.norm(d)
                h = 1e-6
                fd = (float(s.log_prob_fn(y + h * d)) - float(s.log_prob_fn(y - h * d))) / (2 * h)
                an = float(g @ d)
                assert abs(fd - an) <= 1e-5 * max(abs(an), 1.0), f"grad dir: fd {fd} vs {an}"


def test_global_log_prob_and_fitness():
    from gpu_mcmc import GlobalBlackjaxSampler
    o1 = make_objective(70, 8, n_inner=3)
    shared = {0: o1.model.structure[1].thick}          # layer 1 thickness shared between samples
    o2 = make_objective(90, 9, n_inner=3, shared=shared)
    go = GlobalObjective([o1, o2])
    gres = {"global_objective": go, "objectives": [o1, o2]}
    gp = list(go.varying_parameters())
    b = G.get_bounds_array(gp)
    rng = np.random.default_rng(3)
    X = rng.uniform(b[:, 0], b[:, 1], size=(5, len(b)))

    def ref_total(x):
        go.setp(x)
        return o1.chisqr() + o2.chisqr()

    # NOTE: the sampler's x_err-less objective uses pointwise dq via x_err data -> exact reference
    ref = np.array([ref_total(x) for x in X])
    gb = G.GlobalModelsBatchBuilder(gres)
    assert_close(gb.fitness(X), ref, TOL_F64, "GlobalModelsBatchBuilder")
    s = GlobalBlackjaxSampler(gres, n_chains=1, seed=0)
    for x in X[:3]:
        y = np.log((x - b[:, 0]) / (b[:, 1] - x))
        want = -0.5 * ref_total(x) + _logjac(jnp.asarray(y), s._lb, s._ub)
        got = float(s.log_prob_fn(jnp.asarray(y)))
        assert abs(got - want) <= TOL_F64 * abs(want), f"global log_prob {got} vs {want}"
    y0 = jnp.asarray(np.log((X[0] - b[:, 0]) / (b[:, 1] - X[0])))
    g = np.asarray(jax.grad(s.log_prob_fn)(y0))
    d = rng.standard_normal(g.shape)
    d /= np.linalg.norm(d)
    fd = (float(s.log_prob_fn(y0 + 1e-6 * d)) - float(s.log_prob_fn(y0 - 1e-6 * d))) / 2e-6
    assert abs(fd - g @ d) <= 1e-5 * max(abs(fd), 1.0), "global gradient"


def test_jaxns_likelihood():
    from gpu_nested_sampler import _build_jaxns_model
    o = make_objective(75, 11, n_inner=4, log=True, smear=True)
    model, names, _ = _build_jaxns_model(o, use_log_space=True)
    b = G.get_bounds_array(free_params(o))
    X = random_vectors(o, 4, 2)
    ref = -0.5 * refnx_chi2(o, X)
    for x, r in zip(X, ref):
        U = jnp.asarray((x - b[:, 0]) / (b[:, 1] - b[:, 0]))
        got = float(model.log_prob_likelihood(U))
        assert abs(got - r) <= TOL_F64 * abs(r), f"JAXNS loglike {got} vs {r}"


def test_jaxns_parallel_chunk_matches_stock():
    """parallel_chunk only changes how shell points are batched: same keys -> same evidence/samples."""
    from gpu_nested_sampler import run_nested_sampling, _parallel_shell_points
    import jaxns.nested_samplers.sharded.sharded_static as SS
    stock_fn = SS.get_samples
    with _parallel_shell_points(2):
        assert SS.get_samples is not stock_fn, "chunked sampler not installed"
    with _parallel_shell_points(1):
        assert SS.get_samples is stock_fn, "chunk<=1 must leave JAXNS untouched"
    o = make_objective(40, 13, n_inner=2, log=True, smear=True)
    kw = dict(max_samples=600, num_live_points=40, seed=3, verbose=False, n_posterior_samples=200)
    r0 = run_nested_sampling(o, **kw)
    r2 = run_nested_sampling(o, parallel_chunk=2, **kw)
    assert SS.get_samples is stock_fn, "patch must be undone after the run"
    assert r0.total_likelihood_evaluations == r2.total_likelihood_evaluations, \
        (r0.total_likelihood_evaluations, r2.total_likelihood_evaluations)
    assert abs(r0.log_Z_mean - r2.log_Z_mean) <= 1e-6 * max(abs(r0.log_Z_mean), 1.0), (r0.log_Z_mean, r2.log_Z_mean)
    assert np.allclose(r0.posterior_mean, r2.posterior_mean, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. CMA-ES end to end on synthetics (behavioural, not bit-exact)
# ---------------------------------------------------------------------------
def test_cmaes_synthetic_improves_and_returns_f64_chi2():
    from gpu_sweep_optimizer import gpu_fit_models_cmaes
    objs = _two_energy_objs(True, True, nq=(60, 85))
    start = {e: objs[e].chisqr() for e in objs}
    r = gpu_fit_models_cmaes(objs, sorted(objs), popsize=64, n_generations=60, seed=0, tol=0)
    for e in objs:
        fitted = r["fitted_objectives"][e]
        # reported chi² is the exact float64 value of the returned parameters
        X = np.array([[p.value for p in free_params(fitted)]])
        ref = refnx_chi2(fitted, X)[0]
        assert abs(r["best_chisqr"][e] - ref) <= TOL_F64 * ref, (e, r["best_chisqr"][e], ref)
        assert r["best_chisqr"][e] <= start[e] * (1 + 1e-9), "returned something worse than the start"


# ---------------------------------------------------------------------------
# 5. golden file: real Brewer8 models, numbers frozen before the kernel work
# ---------------------------------------------------------------------------
def _golden():
    if not os.path.exists(GOLDEN):
        return None
    return np.load(GOLDEN, allow_pickle=True)


def _build_golden_case(name):
    import make_jax_golden as M
    return M.build_case(M.CASES[name])


def _golden_cases():
    g = _golden()
    if g is None:
        return None, []
    names = sorted({k.split("/")[0] for k in g.files})
    return g, names


def _skip(msg):
    print(f"      (skipped: {msg})")


def test_golden_chi2_and_curves():
    g, names = _golden_cases()
    if g is None:
        return _skip("no golden file")
    sys.path.insert(0, HERE)
    for name in names:
        try:
            objs = _build_golden_case(name)
        except Exception as ex:
            return _skip(f"cannot build {name}: {type(ex).__name__}")
        E = sorted(objs)
        assert list(g[f"{name}/energies"]) == E
        X = g[f"{name}/x"]
        ref = g[f"{name}/chi2_refnx"]
        for f32, tol, key in ((False, TOL_F64, "chi2_jax64"), (True, TOL_F32, "chi2_jax32")):
            b = G.ModelsBatchBuilder(objs, E, use_f32_abeles=f32)
            got = np.asarray(b.fitness_jax(jnp.asarray(X)))
            assert_close(got, ref, tol, f"{name} f32={f32} vs refnx CPU")
            # and vs the frozen output of the pre-rewrite JAX code (much tighter)
            assert_close(got, g[f"{name}/{key}"], 1e-9 if not f32 else 1e-4, f"{name} f32={f32} vs frozen")
        # model curve at the start vector
        for i, e in enumerate(E):
            q = objs[e].data.x
            _, dqf, qo = G._detect_objective_fitness_mode(objs[e])
            qq, cw = G.compute_smear_params(q, dqf, qo)
            l, s_, b_ = G.get_slabs_scale_bkg(objs[e])
            curve = np.asarray(G._jabeles_smeared_pos(jnp.asarray(qq), jnp.asarray(cw), jnp.asarray(l), s_, b_))
            np.testing.assert_allclose(curve, np.asarray(g[f"{name}/curve"][i], float), rtol=1e-9, atol=0)


def test_golden_blackjax_gradients():
    from gpu_mcmc import BlackjaxSampler
    g, names = _golden_cases()
    if g is None:
        return _skip("no golden file")
    for name in names:
        try:
            objs = _build_golden_case(name)
        except Exception as ex:
            return _skip(f"cannot build {name}: {type(ex).__name__}")
        for i, e in enumerate(sorted(objs)):
            s = BlackjaxSampler(objs[e], n_chains=1, seed=0)
            Y = jnp.asarray(g[f"{name}/lp_y"][i])
            v, gr = jax.jit(jax.vmap(jax.value_and_grad(s.log_prob_fn)))(Y)
            assert_close(v, g[f"{name}/lp"][i], 1e-9, f"{name} {e} eV log_prob")
            gold = g[f"{name}/lp_grad"][i]
            rel = np.linalg.norm(np.asarray(gr) - gold, axis=1) / np.linalg.norm(gold, axis=1)
            assert rel.max() < TOL_GRAD, f"{name} {e} eV gradient rel err {rel.max():.2e}"


def test_golden_cmaes():
    """short fixed-seed f32 CMA-ES: not bit-reproducible across kernels (f32 rounding
    reorders the population), so require equal quality, not equal numbers."""
    from gpu_sweep_optimizer import gpu_fit_models_cmaes
    g, names = _golden_cases()
    if g is None:
        return _skip("no golden file")
    for name in names:
        try:
            objs = _build_golden_case(name)
        except Exception as ex:
            return _skip(f"cannot build {name}: {type(ex).__name__}")
        E = sorted(objs)
        r = gpu_fit_models_cmaes(objs, E, popsize=128, n_generations=150, seed=3, tol=0, check_every=10)
        new = np.array([r["best_chisqr"][e] for e in E])
        old = g[f"{name}/cma_chi2"]
        print(f"      {name}: golden {np.round(old, 1)}  new {np.round(new, 1)}  ratio {np.round(new / old, 4)}")
        assert np.all(new <= old * CMA_WORSE), f"{name}: CMA-ES quality regressed: {new} vs {old}"


# ---------------------------------------------------------------------------
def _run_all():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        t = time.perf_counter()
        try:
            f()
            print(f"PASS  {n}  ({time.perf_counter() - t:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL  {n}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
