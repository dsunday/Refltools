"""
kkresponse.py
-------------
Shared provider of the linear Kramers–Kronig response used by the energy-scan fits (escan) and the
linear-combination optics layers (optics).

With the end nodes of an isld curve pinned to the tabulated values (the convention of both users) the KK map is

    sld  = ρ·a(E) + M x_int          isld(ends) = ρ·ai_ends,   isld(interior) = x_int

* M (n × n, zero end columns) depends only on the energy grid — not on the formula, not on the density
  (verified on 1142 cached per-node responses, ≤ 1.5e-9).  Built in one pass by the kkcalc fork
  (``kkcalc.kk_response``), on the GPU if ``KKCALC_BACKEND=jax-gpu``; cached as ``kkgrid_<hash>.npz``.
* a / ai_ends depend on the formula (and grid): two ordinary kkcalc transforms, cached ``kkoff_<formula>_<hash>.npz``,
  with a self-check against an independent transform.  Any density is then a scalar multiply.

Stock kkcalc (no ``kk_response`` module) raises ImportError; callers fall back to per-node transforms.
"""
import hashlib
import os

import numpy as np


def _kk_call(args):
    from .optics import _kk_call as f
    return f(args)


def _backend():
    b = os.environ.get("KKCALC_BACKEND", "numpy").lower()
    return b if b.startswith("jax") else "numpy"


def grid_key(E):
    return hashlib.sha1(np.round(np.asarray(E, float), 4).tobytes()).hexdigest()[:12]


def check_grid(E, window):
    E = np.asarray(E, float)
    if (window is not None and (abs(E[0] - window[0]) > 1e-6 or abs(E[-1] - window[1]) > 1e-6)) \
            or E.size < 4 or not np.all(np.diff(E) > 0):
        raise ValueError("grid does not span the merge window (or is not strictly increasing)")
    return E


def grid_matrix(cache_dir, E, formula, window=None, as_device=False):
    """M (n × n) for the grid E (cached per grid).  ``formula`` only supplies the background nodes next to the
    window (they enter the pole term of the first row); M is independent of it beyond ~1e-9.
    → (M numpy float64, path of the cache file); with ``as_device`` a device array is returned instead of numpy
    when the JAX backend is selected."""
    from kkcalc import kk_response as KR                       # fork only
    E = check_grid(E, window)
    path = os.path.join(cache_dir, f"kkgrid_{grid_key(E)}.npz")
    if os.path.exists(path):
        return np.load(path)["M"], path
    merged = KR.merged_nodes(E, formula)
    Mf = KR.node_response(E, merged["X_before"], merged["X_after"], backend=_backend())
    M = np.array(Mf, dtype=float)                              # device → host once
    M[:, 0] = M[:, -1] = 0.0                                   # end nodes pinned
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(path, E=E, M=M)
    return M, path


def formula_offsets(cache_dir, E, formula, density, x_seed, window, M):
    """a(E) (n,), ai_ends (2,) per unit density, and the number of kkcalc transforms used (0 if cached)."""
    E = np.asarray(E, float)
    n = E.size
    Mi = M[:, 1:-1]
    opath = os.path.join(cache_dir, f"kkoff_{formula}_{grid_key(E)}.npz")
    if os.path.exists(opath):
        o = np.load(opath)
        return o["a"], o["ai_ends"], 0
    xs = np.maximum(np.asarray(x_seed, float), 1e-3)           # an all-zero seed makes kkcalc return NaN
    _, it = _kk_call((E, xs, formula, density, window))
    x0 = xs.copy()
    x0[0], x0[-1] = it[0], it[-1]
    s0, _i0 = _kk_call((E, x0, formula, density, window))
    a = (s0 - Mi @ x0[1:-1]) / density
    ai_ends = np.array([it[0], it[-1]]) / density
    # self-check against an independent transform: a different (smooth) curve at another density
    xi = np.maximum(x0[1:-1] * (1.0 + 0.3 * np.sin(np.linspace(0.0, 9.0, n - 2))), 1e-3)
    rho2 = 1.3 * density
    seed2 = np.concatenate([[x0[0]], xi, [x0[-1]]])
    _, it2 = _kk_call((E, seed2, formula, rho2, window))
    x2 = seed2.copy()
    x2[0], x2[-1] = it2[0], it2[-1]
    s2, i2 = _kk_call((E, x2, formula, rho2, window))
    err = max(float(np.abs(s2 - (rho2 * a + Mi @ xi)).max()), float(np.abs(i2[[0, -1]] - rho2 * ai_ends).max()))
    if not err < 1e-6 * max(1.0, float(np.abs(s2).max())):
        raise RuntimeError(f"fast response disagrees with the kkcalc transform by {err:.2e}")
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(opath, a=a, ai_ends=ai_ends, E=E, formula=formula, check_err=err)
    return a, ai_ends, 4


def response_arrays(cache_dir, E, x_seed, formula, density, window):
    """The dict escan uses ({x0, s0, i0, M, N}) plus an info string, from the shared M and offsets."""
    E = check_grid(E, window)
    n = E.size
    M, gpath = grid_matrix(cache_dir, E, formula, window)
    a, ai_ends, calls = formula_offsets(cache_dir, E, formula, density, x_seed, window, M)
    x0 = np.maximum(np.asarray(x_seed, float), 1e-3)
    x0[0], x0[-1] = density * ai_ends[0], density * ai_ends[1]
    s0 = density * a + M[:, 1:-1] @ x0[1:-1]
    N = np.zeros((n, n))
    N[np.arange(1, n - 1), np.arange(1, n - 1)] = 1.0
    info = (f"fast response matrix (grid cache {os.path.basename(gpath)}, {calls} kkcalc transforms, "
            f"backend {_backend()})")
    return {"x0": x0, "s0": s0, "i0": x0.copy(), "M": M, "N": N}, info


def load_offsets(cache_dir, E, formula):
    """(a, ai_ends) cached by ``response_arrays`` for this formula and grid, or None."""
    path = os.path.join(cache_dir, f"kkoff_{formula}_{grid_key(E)}.npz")
    if not os.path.exists(path):
        return None
    o = np.load(path)
    return o["a"], o["ai_ends"]
