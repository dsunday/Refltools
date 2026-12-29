"""
lm.py
-----
Bounded Levenberg–Marquardt entirely on the device: the whole iteration (residual, Jacobian, damped
normal-equations solve, accept/reject, damping update, convergence tests) is one jitted ``lax.while_loop``.
No per-iteration host↔device copies and no host-side SVD (scipy's ``least_squares(method="trf")`` copies the dense
Jacobian back and factors it on the CPU every iteration).  Because it is a pure function it can be ``vmap``-ed over
starting points (multi-start fits).

Algorithm (Marquardt scaling, Nielsen damping update):
    g = Jᵀr,  D = column norms² of J (floored)                         ← scaling like scipy's x_scale="jac"
    parameters sitting on a bound with the gradient pushing outward (and pinned parameters) are fixed for the step
    δ = argmin ‖Jδ + r‖² + λ‖D^½δ‖² on the free parameters, solved by QR of the augmented matrix [J; √(λD)]
    (stable: conditioning of J, not of JᵀJ — the normal equations lose the degenerate NEXAFS peak directions);
    x' = clip(x + δ, lb, ub)
    gain ρ = (F − F') / pred,  pred = −(gᵀΔ + ½‖JΔ‖²) for the clipped step Δ
    accept if F' < F (Jacobian recomputed only then);  λ ← λ·max(⅓, 1−(2ρ−1)³) on accept, λ·ν (ν doubling) on reject

Status codes follow scipy: 0 max_nfev reached, 1 gtol, 2 ftol, 3 xtol, 5 damping saturated (no improving step found; the point is a
local optimum to the working precision).
``nfev`` counts residual evaluations (the initial one included), as scipy's ``least_squares`` does; ``njev`` the
Jacobian evaluations (the first one included).
"""
import jax
import jax.numpy as jnp
from jax import lax

try:
    from jax.core import eval_jaxpr as jax_eval_jaxpr
except ImportError:                                   # newer jax
    from jax.extend.core import eval_jaxpr as jax_eval_jaxpr


def make_lm(residual, jac, ftol=1e-8, xtol=1e-8, gtol=1e-10, lam0=1e-3, lam_max=1e16, up=None, down=3.0,
            ftol_rho=0.25, lam_conv=0.1, mode="qr"):
    """Build ``solve(x0, lb, ub, free, max_nfev) -> (x, cost, nfev, status, njev)`` for residual(x) → (m,) and
    jac(x) → (m, n).  ``free`` is a boolean mask (pinned parameters False).  Pure / jittable / vmappable
    over x0 (and lb/ub/free).  ``mode``: "qr" (QR of the augmented matrix: conditioning of J; robust, ~O(m n²) per trial)
    or "normal" (Cholesky of JᵀJ + λD with JᵀJ formed once per Jacobian: far cheaper per trial for large n; damping keeps
    it well conditioned)."""

    def solve(x0, lb, ub, free, max_nfev):
        x0 = jnp.clip(x0, lb, ub)
        r0 = residual(x0)
        cost0 = 0.5 * jnp.dot(r0, r0)
        dt = x0.dtype
        J0 = jnp.zeros((r0.shape[0], x0.shape[0]), dt)               # placeholder: computed on the first pass (stale)
        n0 = x0.shape[0]
        H0 = jnp.zeros((n0, n0) if mode == "normal" else (1, 1), dt)
        state = (x0, r0, J0, cost0, jnp.asarray(lam0, dt), jnp.asarray(2.0, dt),
                 jnp.asarray(1, jnp.int32), jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32),
                 jnp.asarray(True), H0)

        def cond(s):
            return (s[7] == 0) & (s[6] < max_nfev)

        def body(s):
            x, r, J, cost, lam, nu, nfev, status, njev, stale, H = s
            J = lax.cond(stale, lambda: jac(x), lambda: J)               # one Jacobian trace (also the first pass)
            njev = njev + stale.astype(jnp.int32)
            g = J.T @ r
            if mode == "normal":
                H = lax.cond(stale, lambda: J.T @ J, lambda: H)
                d = jnp.diag(H)
            else:
                d = jnp.sum(J * J, axis=0)
            D = jnp.maximum(d, 1e-12 * jnp.max(d) + 1e-30)
            fixed_out = ((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0))
            fr = free & ~fixed_out
            pg = jnp.where(fr, g, 0.0)
            gnorm = jnp.max(jnp.abs(pg))
            n = x.shape[0]
            if mode == "normal":
                A = jnp.where(fr[:, None] & fr[None, :], H + lam * jnp.diag(D), 0.0) + jnp.diag(jnp.where(fr, 0.0, 1.0))
                delta = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), jnp.where(fr, -g, 0.0))
            else:
                Dm = jnp.where(fr, jnp.sqrt(lam * D), 1.0)
                A = jnp.concatenate([J * fr[None, :], jnp.diag(Dm)], axis=0)   # fixed columns zeroed, unit diagonal
                bvec = jnp.concatenate([-r, jnp.zeros(n, r.dtype)])
                Q, R = jnp.linalg.qr(A)
                delta = jax.scipy.linalg.solve_triangular(R, Q.T @ bvec)
            x_try = jnp.clip(x + delta, lb, ub)
            dx = x_try - x
            Jdx = J @ dx
            pred = -(jnp.dot(g, dx) + 0.5 * jnp.dot(Jdx, Jdx))
            r_try = residual(x_try)
            cost_try = 0.5 * jnp.dot(r_try, r_try)
            ok = jnp.isfinite(cost_try) & jnp.all(jnp.isfinite(dx))
            actual = cost - cost_try
            accept = ok & (actual > 0)
            rho = actual / jnp.maximum(pred, 1e-300)
            if up is None:                                           # Nielsen: ν doubles on every consecutive reject
                lam_acc = lam * jnp.maximum(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                lam_new = jnp.where(accept, lam_acc, lam * nu)
                nu_new = jnp.where(accept, 2.0, 2.0 * nu)
            else:                                                    # fixed factors: ×up on reject, ÷down on a good step
                lam_acc = jnp.where(rho > 0.25, lam / down, lam)
                lam_new = jnp.where(accept, lam_acc, lam * up)
                nu_new = nu
            x_new = jnp.where(accept, x_try, x)
            r_new = jnp.where(accept, r_try, r)
            cost_new = jnp.where(accept, cost_try, cost)
            small_step = jnp.linalg.norm(dx) < xtol * (xtol + jnp.linalg.norm(x))
            st = jnp.where(gnorm < gtol, 1,
                 jnp.where(accept & (actual < ftol * cost) & (rho > ftol_rho) & (lam < lam_conv), 2,
                 jnp.where(small_step & (lam < lam_conv), 3,
                 jnp.where(lam_new > lam_max, 5, 0))))
            return (x_new, r_new, J, cost_new, jnp.minimum(lam_new, 1e30), nu_new, nfev + 1, st.astype(jnp.int32),
                    njev, accept, H)

        x, r, J, cost, lam, nu, nfev, status, njev, stale, H = lax.while_loop(cond, body, state)
        return x, cost, nfev, status, njev

    return solve


JAC_CHUNK = 256


def chunked_jacfwd(f, n, chunk=None):
    """Forward-mode Jacobian of f (ℝⁿ → ℝᵐ) in passes of ``chunk`` columns (jax.jacfwd pushes all n tangents through f
    at once: memory ∝ n; the 1096-parameter carbon two-layer fit ran out of 48 GB that way).  n ≤ chunk → jacfwd."""
    chunk = chunk or JAC_CHUNK
    if n <= chunk:
        return jax.jacfwd(f)
    nb = -(-n // chunk)

    def jac(x):
        _, f_jvp = jax.linearize(f, x)
        basis = jnp.eye(nb * chunk, n, dtype=x.dtype).reshape(nb, chunk, n)
        cols = lax.map(jax.vmap(f_jvp), basis)                        # (nb, chunk, m)
        return cols.reshape(nb * chunk, -1)[:n].T
    return jac


_CACHE_ON = []


def enable_compile_cache(path=None):
    """Persistent XLA compilation cache (default ~/.cache/rsoxr_jax; override with REFLTOOLS_JAX_CACHE, "0" = off).
    A fit's compiled program is then reused across runs and processes with the same array shapes (see ``lm_fit``)."""
    import os
    if _CACHE_ON:
        return _CACHE_ON[0]
    path = path or os.environ.get("REFLTOOLS_JAX_CACHE") or os.path.expanduser("~/.cache/rsoxr_jax")
    if path == "0":
        _CACHE_ON.append(None)
        return None
    os.makedirs(path, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    _CACHE_ON.append(path)
    return path


def greedy_coloring(pattern):
    """Column colouring of a boolean sparsity pattern (m, n): columns of one colour share no row, so one JVP with the
    indicator of a colour recovers all their entries.  Densest columns first.  → (color_of_col (n,), n_colors)."""
    import numpy as np
    m, n = pattern.shape
    order = np.argsort(-pattern.sum(axis=0), kind="stable")
    occ = np.zeros((0, m), dtype=bool)
    col = np.zeros(n, dtype=np.int32)
    for j in order:
        c = pattern[:, j]
        hit = (occ & c).any(axis=1) if occ.shape[0] else np.zeros(0, bool)
        free_c = np.nonzero(~hit)[0]
        if free_c.size:
            k = int(free_c[0])
        else:
            occ = np.vstack([occ, np.zeros((1, m), dtype=bool)])
            k = occ.shape[0] - 1
        occ[k] |= c
        col[j] = k
    return col, int(occ.shape[0])


SPARSE_MIN = 100          # parameters: below this the dense forward-mode Jacobian is cheap
NORMAL_MIN = 256          # parameters: above this the damped step uses Cholesky of JᵀJ + λD (QR below)


def _chain_setup(stages, x0, lb, ub, jac_chunk, seed, max_frac=0.25):
    """Prepare the chain-rule Jacobian of ``lm_fit(stages=...)``: trace G and R with their constants hoisted, find the
    sparsity pattern of ∂R/∂(g, x[direct]) from one dense Jacobian at a perturbed point, colour it.  → None when the
    colouring needs more than a quarter of the parameter count in JVPs (then the plain Jacobian is used), else a dict
    with ``consts`` and ``fns(consts) -> (res, jac)`` (to be called inside the jitted solve)."""
    import numpy as np
    G, R, direct = stages
    direct = np.asarray(direct, dtype=int)
    n = x0.shape[0]
    cjG = jax.make_jaxpr(G)(x0)
    ng = cjG.out_avals[0].shape[0]
    g0 = jnp.zeros(ng, x0.dtype)
    cjR = jax.make_jaxpr(R)(g0, x0)
    m = cjR.out_avals[0].shape[0]
    nd = direct.size
    nu = ng + nd
    cG = tuple(jnp.asarray(c) for c in cjG.consts)
    cR = tuple(jnp.asarray(c) for c in cjR.consts)
    jG, jR = cjG.jaxpr, cjR.jaxpr
    direct_j = jnp.asarray(direct)

    def Gx(x, cs):
        return jax_eval_jaxpr(jG, cs[0], x)[0]

    def Ru(u, x, cs):                               # residuals as a function of u = (g, x[direct])
        return jax_eval_jaxpr(jR, cs[1], u[:ng], x.at[direct_j].set(u[ng:]))[0]

    cs = (cG, cR)

    @jax.jit
    def dense_u(x, cs):
        u0 = jnp.concatenate([Gx(x, cs), x[direct_j]])
        return chunked_jacfwd(lambda u: Ru(u, x, cs), nu, jac_chunk)(u0)

    rng = np.random.default_rng(seed)
    lbn, ubn = np.asarray(lb, float), np.asarray(ub, float)
    width = np.where(np.isfinite(ubn - lbn), ubn - lbn, 1.0)
    x1 = np.clip(np.asarray(x0) + 0.03 * width * rng.uniform(-1, 1, n), lbn, ubn)
    # the pattern depends only on the program and its constants (energies, grids, data masks): cached on disk by content
    import hashlib, os
    cdir = enable_compile_cache()
    key = hashlib.sha1(str((jG, jR, m, ng, direct.tolist())).encode())
    for c in (*cG, *cR):
        key.update(np.ascontiguousarray(np.asarray(c)).tobytes())
    cpath = os.path.join(cdir, f"chainpat_{key.hexdigest()[:20]}.npz") if cdir else None
    patt = ccol = None
    if cpath and os.path.exists(cpath):
        z = np.load(cpath)
        patt = np.unpackbits(z["patt"], axis=1)[:, :nu].astype(bool)
        ccol, ncol = z["ccol"], int(z["ncol"])
    else:
        patt = np.asarray(dense_u(jnp.asarray(x1), cs)) != 0.0
        ccol, ncol = greedy_coloring(patt)
        if cpath:
            np.savez_compressed(cpath, patt=np.packbits(patt, axis=1), ccol=ccol, ncol=ncol)
    if ncol >= max_frac * n:
        return None
    T = np.zeros((ncol, nu))
    T[ccol, np.arange(nu)] = 1.0
    sp = (jnp.asarray(patt), jnp.asarray(ccol), jnp.asarray(T))
    chunk = jac_chunk or JAC_CHUNK

    def fns(cs_all):
        cs, (patt_, ccol_, T_) = cs_all
        res = lambda x: jax_eval_jaxpr(jR, cs[1], Gx(x, cs), x)[0]

        def jac(x):
            g = Gx(x, cs)
            A = chunked_jacfwd(lambda z: Gx(z, cs), n, jac_chunk)(x)                  # (ng, n)
            u0 = jnp.concatenate([g, x[direct_j]])
            _, f_jvp = jax.linearize(lambda u: Ru(u, x, cs), u0)
            nb = -(-T_.shape[0] // chunk)
            Tp = jnp.zeros((nb * chunk, nu), T_.dtype).at[:T_.shape[0]].set(T_).reshape(nb, chunk, nu)
            JC = lax.map(jax.vmap(f_jvp), Tp).reshape(nb * chunk, -1)[:T_.shape[0]]    # (colors, m)
            Ju = JC.T[:, ccol_] * patt_                                                # (m, nu)
            return (Ju[:, :ng] @ A).at[:, direct_j].add(Ju[:, ng:])
        return res, jac

    return {"consts": (cs, sp), "fns": fns, "ncol": ncol, "ng": ng}


def lm_fit(residual, x0, lb, ub, free, max_nfev, jac_chunk=None, sparse="auto", mode="auto", seed=0, stages=None, **kw):
    """Bounded LM fit of ``residual(x)`` from x0, compiled with the problem's constants (arrays closed over by
    ``residual``: data, response matrices, grids) hoisted to explicit arguments (jaxpr re-evaluation).  The compiled
    program then depends only on shapes and structure, so it is served from the persistent cache (``enable_compile_cache``)
    for any later fit of the same shape — another density, another start, another sample on the same grid.

    sparse: "auto" (n ≥ SPARSE_MIN) | True | False.  The structural sparsity pattern of the Jacobian is found once from
    dense Jacobians at x0 and a perturbed point, the columns are coloured (columns sharing no row get one colour) and each
    iteration needs one JVP per colour instead of one per parameter — e.g. 1096 → ~tens for the per-energy KK nodes.
    mode: "auto" | "qr" | "normal" (see make_lm).
    stages: optional (G, R, direct) with residual(x) = R(G(x), x): G(x) → flat vector g of intermediates (e.g. optical
    constants on the energy grid), R(g, x) → residuals, ``direct`` = indices of x entering R other than through G.  Then
    J = ∂R/∂g · ∂G/∂x + ∂R/∂x|direct: ∂R/∂g is sparse (each residual sees the few nodes of its own energy) and is
    recovered with one JVP per colour, ∂G/∂x (cheap, linear-ish) is dense, and the product is one matmul.  Used when
    it needs far fewer JVPs than the dense Jacobian (info["sparse"] == "chain"); else the plain path is used.
    → (x, cost, nfev, status, njev, info) with numpy / python scalars; ``info`` = {"colors", "mode", "sparse"}."""
    import numpy as np
    enable_compile_cache()
    x0 = jnp.asarray(x0)
    # hoist the arrays the residual closes over (data, response matrices, grids: baked into the program as literals
    # by a plain jit) into explicit arguments: trace once, re-evaluate the jaxpr with the constants as inputs
    n = x0.shape[0]
    chain = _chain_setup(stages, x0, lb, ub, jac_chunk, seed) if (stages is not None and
                                                                  (n >= SPARSE_MIN if sparse == "auto" else bool(sparse))) else None
    if chain is not None:
        lbj, ubj = jnp.asarray(lb), jnp.asarray(ub)
        mode = ("normal" if n > NORMAL_MIN else "qr") if mode == "auto" else mode

        @jax.jit
        def run_chain(x0, lb, ub, free, nmax, cs):
            res, jac = chain["fns"](cs)
            return make_lm(res, jac, mode=mode, **kw)(x0, lb, ub, free, nmax)

        x, cost, nfev, status, njev = run_chain(x0, lbj, ubj, jnp.asarray(free), jnp.asarray(max_nfev, jnp.int32),
                                                chain["consts"])
        return (np.asarray(x), float(cost), int(nfev), int(status), int(njev),
                {"colors": chain["ncol"], "mode": mode, "sparse": "chain", "n_g": chain["ng"]})
    cj = jax.make_jaxpr(residual)(x0)
    consts = tuple(jnp.asarray(c) for c in cj.consts)
    jaxpr = cj.jaxpr
    use_sparse = (n >= SPARSE_MIN) if sparse == "auto" else bool(sparse)
    mode = ("normal" if n > NORMAL_MIN else "qr") if mode == "auto" else mode
    lbj, ubj = jnp.asarray(lb), jnp.asarray(ub)
    sp = None
    info = {"colors": n, "mode": mode, "sparse": False}
    if use_sparse:
        @jax.jit
        def dense(x, consts):
            res = lambda z: jax_eval_jaxpr(jaxpr, consts, z)[0]
            return chunked_jacfwd(res, n, jac_chunk)(x)

        rng = np.random.default_rng(seed)
        width = np.where(np.isfinite(np.asarray(ub) - np.asarray(lb)), np.asarray(ub) - np.asarray(lb), 1.0)
        x1 = np.clip(np.asarray(x0) + 0.03 * width * rng.uniform(-1, 1, n), np.asarray(lb), np.asarray(ub))
        patt = np.zeros((cj.out_avals[0].shape[0], n), dtype=bool)
        for xp in (np.asarray(x0), x1):
            patt |= np.asarray(dense(jnp.asarray(xp), consts)) != 0.0
        ccol, ncol = greedy_coloring(patt)
        if ncol < 0.6 * n:                                         # worth it
            T = np.zeros((ncol, n))
            T[ccol, np.arange(n)] = 1.0
            sp = (jnp.asarray(patt), jnp.asarray(ccol), jnp.asarray(T))
            info.update(colors=ncol, sparse=True)

    @jax.jit
    def run(x0, lb, ub, free, nmax, consts, sp):
        res = lambda x: jax_eval_jaxpr(jaxpr, consts, x)[0]
        if sp is None:
            jac = chunked_jacfwd(res, n, jac_chunk)
        else:
            patt, ccol, T = sp
            chunk = jac_chunk or JAC_CHUNK
            nb = -(-T.shape[0] // chunk)

            def jac(x):
                _, f_jvp = jax.linearize(res, x)
                Tp = jnp.zeros((nb * chunk, n), T.dtype).at[:T.shape[0]].set(T).reshape(nb, chunk, n)
                JC = lax.map(jax.vmap(f_jvp), Tp).reshape(nb * chunk, -1)[:T.shape[0]]      # (colors, m)
                return JC.T[:, ccol] * patt
        return make_lm(res, jac, mode=mode, **kw)(x0, lb, ub, free, nmax)

    out = run(x0, lbj, ubj, jnp.asarray(free), jnp.asarray(max_nfev, jnp.int32), consts, sp)
    x, cost, nfev, status, njev = out
    return np.asarray(x), float(cost), int(nfev), int(status), int(njev), info


def hoisted(fn, *args):
    """Evaluate ``fn(*args)`` (any pytree output) as ONE jitted program whose closed-over arrays are explicit arguments:
    served from the persistent compile cache for any later call with the same structure and shapes (an eager call
    dispatches op by op; a plain jit would compile with the constants baked in)."""
    enable_compile_cache()
    cj, out_shape = jax.make_jaxpr(fn, return_shape=True)(*args)
    consts = [jnp.asarray(c) for c in cj.consts]
    out_tree = jax.tree_util.tree_structure(out_shape)
    jaxpr = cj.jaxpr

    @jax.jit
    def run(consts, leaves):
        return jax_eval_jaxpr(jaxpr, consts, *leaves)

    flat = run(consts, jax.tree_util.tree_leaves(args))
    return jax.tree_util.tree_unflatten(out_tree, flat)


def hoisted_callable(fn, example):
    """``x -> fn(x)`` as a jitted function whose closed-over arrays are explicit arguments (like :func:`hoisted`, but
    reusable for many calls): traced once from ``example``, compiled lazily on the first call and served from the
    persistent cache in any later process / for any later data of the same shapes."""
    enable_compile_cache()
    cj, out_shape = jax.make_jaxpr(fn, return_shape=True)(example)
    consts = [jnp.asarray(c) for c in cj.consts]
    out_tree = jax.tree_util.tree_structure(out_shape)
    jaxpr = cj.jaxpr

    @jax.jit
    def run(consts, x):
        return jax_eval_jaxpr(jaxpr, consts, x)

    def call(x):
        return jax.tree_util.tree_unflatten(out_tree, run(consts, x))
    return call
