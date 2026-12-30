"""
optics.py
---------
Linear-combination layers: a layer whose SLD at every energy is

    SLD(E) = Σ_j  c_j · T_j(E)            (real and imaginary part)

with tabulated component tables T_j (a reference spectrum, a second material for
a blend, the KK-consistent tables of NEXAFS building-block peaks and of their
position / width derivatives) and free coefficients c_j.  The coefficients are
ordinary refnx Parameters; one Parameter object shared by all energies makes the
layer's optical constants a *global* model (a handful of numbers instead of one
free SLD per energy).

Why linear:  the GPU kernels map free parameters to slab cells through a linear
map (gpu_reflect._build_param_map); everything here — density / amplitude scale,
blend fractions, peak heights, and the position / FWHM flexibility of a peak
(first-order tangent components, see peak_components) — enters that map linearly.

LinCombSlab is a refnx Slab that (a) lists the coefficient Parameters among its
parameters (refnx drops anything appended to a stock Slab's parameters, and the
constraint on the SLD alone does not make a dependency visible to
objective.parameters.flattened()), and (b) carries `linear_optics = True` so
gpu_reflect.ModelsBatchBuilder switches to its per-energy linear map.
"""
import numpy as np
from refnx.analysis import Parameter, Parameters
from refnx.analysis.parameter import BaseParameter
from refnx.reflect import Slab


class LinCombSlab(Slab):
    """Slab with extra coefficient Parameters (see module docstring)."""
    linear_optics = True

    def __init__(self, thick, sld, rough, name="", vfsolv=0, interface=None, coefs=()):
        super().__init__(thick, sld, rough, name=name, vfsolv=vfsolv, interface=interface)
        self.coefs = list(coefs)

    @property
    def parameters(self):
        p = super().parameters
        p.data = list(p.data) + list(self.coefs)
        return p

    @classmethod
    def from_slab(cls, slab, coefs=()):
        new = cls(slab.thick, slab.sld, slab.rough, name=slab.name,
                  vfsolv=slab.vfsolv, interface=slab.interfaces, coefs=coefs)
        return new


def make_coefficient(name, spec):
    """
    spec: number (fixed) | (lo, hi, start) | (lo, hi, start, vary) | dict
    → refnx Parameter, or a float if fixed.
    """
    if isinstance(spec, dict):
        lo, hi, start = spec["lo"], spec["hi"], spec["start"]
        vary = spec.get("vary", True)
    elif isinstance(spec, (list, tuple)):
        lo, hi, start = (float(x) for x in spec[:3])
        vary = bool(spec[3]) if len(spec) > 3 else True
    else:
        return float(spec)
    if not vary or hi <= lo:
        return float(start)
    if not lo <= start <= hi:
        raise ValueError(f"coefficient {name}: start {start} outside [{lo}, {hi}]")
    return Parameter(float(start), name=name, vary=True, bounds=(float(lo), float(hi)))


def attach(structure, layer, tables, coefs, energy):
    """
    Turn structure[layer] into a LinCombSlab whose SLD is Σ coef·table at `energy`.

    tables : [(name, ndarray [E, Re, Im])] component tables (interpolated at `energy`)
    coefs  : {name: Parameter | float}
    Returns the list of coefficient Parameters (varying ones) attached.
    """
    idx = [i for i, c in enumerate(structure) if c.name == layer]
    if len(idx) != 1:
        raise KeyError(f"layer '{layer}' found {len(idx)}× in the structure")
    i = idx[0]
    slab = structure[i]
    re_expr, im_expr, attached = 0.0, 0.0, []
    for name, tab in tables:
        c = coefs[name]
        tr = float(np.interp(energy, tab[:, 0], tab[:, 1]))
        ti = float(np.interp(energy, tab[:, 0], tab[:, 2]))
        re_expr = re_expr + c * tr
        im_expr = im_expr + c * ti
        if isinstance(c, Parameter):
            attached.append(c)
    slab.sld.real.constraint = re_expr
    slab.sld.imag.constraint = im_expr
    structure[i] = LinCombSlab.from_slab(slab, coefs=attached)
    return attached



# ---------------------------------------------------------------------------
# exact (nonlinear) building-block peaks
# ---------------------------------------------------------------------------
class ExactOptics:
    """
    Optical constants of one layer from exact Gaussian building-block peaks (recipe optics.peaks.exact=True):

        isld(E) = c0·base_i(E) + Σ_m c_m·mix_m,i(E) + pert(E)
        sld(E)  = c0·base_s(E) + Σ_m c_m·mix_m,s(E) + (M_int · pert_int)(E)       (KK, response matrix of the grid)
        pert(E) = Σ_p [ (c0·h_p + dh_p)·G(E; μ_p + pos_p, w_p + fw_p)  −  c0·h_p·G(E; μ_p, w_p) ]

    (G = unit-height Gaussian, w = FWHM, E on the model's axis: grid + shift; pert vanishes at the two end nodes).  c0, c_m,
    dh, pos, fw are the layer's coefficients.  At small pos / fw this is the committed linear map with dmu = heff·pos,
    dw = heff·fw (heff = c0·h + dh).  Evaluated in NumPy (refnx constraint, float64 reference) and in JAX
    (ModelsBatchBuilder, all energies and population members at once).
    """

    def __init__(self, E, Mint, peaks, shift, base, mixes, shared, keys, fixed):
        self.E = np.asarray(E, float)                    # KK grid; every data energy is a node
        self.Mint = np.asarray(Mint, float)              # (n, n-2) response matrix without the end columns
        self.peaks = peaks                               # [{"name", "mu", "w", "h"}]
        self.shift = float(shift)
        self.base = np.asarray(base, float)              # [E, Re, Im] table
        self.mixes = [(n, np.asarray(t, float)) for n, t in mixes]
        self.shared = bool(shared)
        self.keys = list(keys)                           # coefficient keys: 'c:scale', 'c:<mix>', 'dh:<p>', 'pos:<p>', 'fw:<p>'
        self.fixed = dict(fixed)                         # key -> value for the non-varying ones
        self.comp = None                                 # free_composition.CompositionBase: n:<El> / rho coefficients
        self._cache = {}

    # -- static per-energy pieces -------------------------------------------------
    def node(self, e):
        i = int(np.searchsorted(self.E, e - 1e-6))
        if i >= self.E.size or abs(self.E[i] - e) > 1e-5:
            raise ValueError(f"energy {e:g} eV is not a node of the KK grid")
        return i

    def tab_at(self, e):
        """(base_re, base_im, [mix_re], [mix_im]) interpolated at e (cached)."""
        r = self._cache.get(e)
        if r is None:
            ip = lambda t: (float(np.interp(e, t[:, 0], t[:, 1])), float(np.interp(e, t[:, 0], t[:, 2])))
            b = ip(self.base)
            m = [ip(t) for _, t in self.mixes]
            r = self._cache[e] = (b[0], b[1], [x[0] for x in m], [x[1] for x in m], self.node(e))
        return r

    @staticmethod
    def _g(x, mu, w):
        return np.exp(-0.5 * ((x - mu) / (w / FWHM2SIG)) ** 2)

    def _vals(self, v):
        """coefficient values: v (dict) overlaid on the fixed ones."""
        o = dict(self.fixed)
        o.update(v)
        return o

    def _comp_np(self, v):
        """(n (n_el,), rho) from coefficient values (free composition)."""
        return np.array([v[f"n:{s}"] for s in self.comp.symbols], float), float(v["rho"])

    # -- NumPy (refnx constraint / reference) -------------------------------------
    def pert_np(self, v, rc=None):
        v = self._vals(v)
        if rc is None:
            rc = self.comp.base_np(*self._comp_np(v))[2] if self.comp is not None else 1.0
        c0 = v.get("c:scale", 1.0)
        x = self.E + self.shift
        pert = np.zeros_like(self.E)
        for p in self.peaks:
            n = p["name"]
            h = p["h"] * (rc[p.get("edge", 0)] if np.ndim(rc) else rc)       # rc: one ratio per edge (free composition)
            pert += ((c0 * h + v.get(f"dh:{n}", 0.0)) * self._g(x, p["mu"] + v.get(f"pos:{n}", 0.0), p["w"] + v.get(f"fw:{n}", 0.0))
                     - c0 * h * self._g(x, p["mu"], p["w"]))
        pert[0] = pert[-1] = 0.0
        return pert

    def eval_np(self, v, e):
        """(sld_real, sld_imag) at energy e for coefficient values v {key: float}."""
        vv = self._vals(v)
        c0 = vv.get("c:scale", 1.0)
        br, bi, mr, mi, i = self.tab_at(e)
        rc = None
        if self.comp is not None:                                   # free composition: base optical constants from (n, rho)
            s0, i0, rc = self.comp.base_np(*self._comp_np(vv))
            br, bi = float(s0[i]), float(i0[i])
        re, im = c0 * br, c0 * bi
        for (n, _), a, b in zip(self.mixes, mr, mi):
            c = vv.get(f"c:{n}", 0.0)
            re += c * a
            im += c * b
        pert = self.pert_np(vv, rc)
        return re + float(self.Mint[i] @ pert[1:-1]), im + float(pert[i])

    def curve_np(self, v):
        """(sld_real, sld_imag) on the whole KK grid for coefficient values v {key: float}: the same maths as `eval_np`
        at every node (posterior envelopes, plots)."""
        vv = self._vals(v)
        c0 = vv.get("c:scale", 1.0)
        rc = None
        if self.comp is not None:
            br, bi, rc = self.comp.base_np(*self._comp_np(vv))
        else:
            br, bi = (np.interp(self.E, self.base[:, 0], self.base[:, k]) for k in (1, 2))
        re, im = c0 * np.asarray(br), c0 * np.asarray(bi)
        for n, t in self.mixes:
            c = vv.get(f"c:{n}", 0.0)
            re = re + c * np.interp(self.E, t[:, 0], t[:, 1])
            im = im + c * np.interp(self.E, t[:, 0], t[:, 2])
        pert = self.pert_np(vv, rc)
        return re + self.Mint @ pert[1:-1], im + pert

    # -- JAX ------------------------------------------------------------------------
    def _jax_static(self, energies):
        import jax.numpy as jnp
        key = ("jax", tuple(float(e) for e in energies))
        r = self._cache.get(key)
        if r is None:                              # NumPy only: this runs inside jit traces, nothing traced may be cached
            rows = [self.tab_at(float(e)) for e in energies]
            nodes = np.array([t[4] for t in rows])
            r = self._cache[key] = dict(
                br=np.array([t[0] for t in rows]), bi=np.array([t[1] for t in rows]),
                mr=np.array([t[2] for t in rows]).reshape(len(rows), len(self.mixes)),
                mi=np.array([t[3] for t in rows]).reshape(len(rows), len(self.mixes)),
                nodes=nodes, Mrows=self.Mint[nodes])
        return {k: jnp.asarray(v) for k, v in r.items()}

    def _eval_jax(self, theta, st):
        """theta: {key: (P,) array or float} (varying + fixed); st: static arrays of m energies → (m, P) re, im."""
        import jax.numpy as jnp
        th = dict(self.fixed)
        th.update(theta)
        c0 = th.get("c:scale", 1.0)
        P = max([jnp.shape(v)[0] for v in th.values() if jnp.ndim(v) == 1] or [1])
        c0 = jnp.broadcast_to(jnp.asarray(c0, jnp.float64), (P,))
        x = jnp.asarray(self.E + self.shift)
        pert = jnp.zeros((P, x.shape[0]), jnp.float64)
        sg = 1.0 / FWHM2SIG
        # peak heights / centres / widths as ARRAYS (not Python floats): scalars would be baked into the jaxpr as literals, so
        # every new density / formula (heights scale with the carbon atom density) would be a different program and recompile
        PH, PM, PW = (jnp.asarray(np.array([p[k] for p in self.peaks], float)) for k in ("h", "mu", "w"))
        if self.comp is not None:                                   # free composition: base re / im and r_C from (n, rho)
            nn = jnp.stack([jnp.broadcast_to(jnp.asarray(th[f"n:{sy}"], jnp.float64), (P,)) for sy in self.comp.symbols], axis=1)
            rho = jnp.broadcast_to(jnp.asarray(th["rho"], jnp.float64), (P,))
            cre, cim, rc = self.comp.base_jax(nn, rho, st["nodes"], st["Mrows"])        # (P, m), (P, m), (P,)
        else:
            rc = None
        for k, p in enumerate(self.peaks):
            n = p["name"]
            hk = PH[k] if rc is None else PH[k] * rc[:, self.peaks[k].get("edge", 0)]       # (P,) with composition, scalar otherwise
            h = c0 * hk + th.get(f"dh:{n}", 0.0)
            mu = PM[k] + th.get(f"pos:{n}", 0.0)
            w = PW[k] + th.get(f"fw:{n}", 0.0)
            g1 = jnp.exp(-0.5 * ((x[None, :] - jnp.reshape(mu, (-1, 1))) / (jnp.reshape(w, (-1, 1)) * sg)) ** 2)
            g0 = jnp.exp(-0.5 * ((x - PM[k]) / (PW[k] * sg)) ** 2)
            pert = pert + jnp.reshape(h, (-1, 1)) * g1 - jnp.reshape(c0 * hk, (-1, 1)) * g0[None, :]
        pert = pert.at[:, 0].set(0.0).at[:, -1].set(0.0)
        if self.comp is not None:
            re = c0[None, :] * cre.T + (st["Mrows"] @ pert[:, 1:-1].T)
            im = c0[None, :] * cim.T + pert[:, st["nodes"]].T
        else:
            re = c0[None, :] * st["br"][:, None] + (st["Mrows"] @ pert[:, 1:-1].T)
            im = c0[None, :] * st["bi"][:, None] + pert[:, st["nodes"]].T
        for j, (n, _) in enumerate(self.mixes):
            c = jnp.broadcast_to(jnp.asarray(th.get(f"c:{n}", 0.0), jnp.float64), (P,))
            re = re + c[None, :] * st["mr"][:, j][:, None]
            im = im + c[None, :] * st["mi"][:, j][:, None]
        return re, im

    def eval_jax(self, theta, energies):
        """Coefficients theta {key: (E, P)} (one value set per energy) → (re, im) each (E, P) at `energies`.
        Shared coefficients (one global parameter) are evaluated once from the first energy's values and reused."""
        import jax
        import jax.numpy as jnp
        st = self._jax_static(energies)
        if self.shared:
            return self._eval_jax({k: v[0] for k, v in theta.items()}, st)
        def one(a):
            th, s = a
            r, i = self._eval_jax(th, {k: v[None] for k, v in s.items()})
            return r[0], i[0]
        return jax.lax.map(one, (theta, st))


class ExactSLD(BaseParameter):
    """refnx expression: real / imaginary SLD of an ExactOptics layer at one energy from its coefficient
    Parameters (shared objects stay shared, so the global-fit machinery sees the dependency)."""

    def __init__(self, exact, coefs, energy, part):
        super().__init__()
        self.exact, self.coefs, self.energy, self.part = exact, dict(coefs), float(energy), part
        self._deps = [c for c in self.coefs.values() if isinstance(c, Parameter)]
        self._vary = False

    def _eval(self):
        v = {k: (c.value if isinstance(c, Parameter) else float(c)) for k, c in self.coefs.items()}
        re, im = self.exact.eval_np(v, self.energy)
        return re if self.part == "re" else im

    def __repr__(self):
        return f"ExactSLD({self.part}, {self.energy:g} eV)"


class ExactCombSlab(LinCombSlab):
    """LinCombSlab whose SLD comes from ExactOptics (nonlinear in the coefficients): the GPU kernels evaluate
    ``exact_optics`` instead of the finite-difference linear parameter map."""
    linear_optics = False
    exact_optics = None
    exact_coefs = None


def attach_exact(structure, layer, exact, coefs, energy):
    """structure[layer] → ExactCombSlab with the exact optics at `energy`; returns the varying coefficient Parameters."""
    idx = [i for i, c in enumerate(structure) if c.name == layer]
    if len(idx) != 1:
        raise KeyError(f"layer '{layer}' found {len(idx)}× in the structure")
    i = idx[0]
    slab = structure[i]
    slab.sld.real.constraint = ExactSLD(exact, coefs, energy, "re")
    slab.sld.imag.constraint = ExactSLD(exact, coefs, energy, "im")
    attached = [c for c in coefs.values() if isinstance(c, Parameter)]
    new = ExactCombSlab.from_slab(slab, coefs=attached)
    new.exact_optics = exact
    new.exact_coefs = dict(coefs)
    structure[i] = new
    return attached


# ---------------------------------------------------------------------------
# component tables from a recipe layer
# ---------------------------------------------------------------------------
import hashlib
import json
import os

FWHM2SIG = 2.0 * np.sqrt(2.0 * np.log(2.0))
OUTER_STEP = 2.0


def coef_key(kind, name):
    return f"{kind}:{name}"


def kk_grid(Ed, window=None, step=0.1, outer=OUTER_STEP, gap=40.0):
    """Energy nodes for the KK transforms: `step` over each cluster of data energies, `outer` eV between and outside them,
    ending at the window edges (default data range −20 / +30 eV, as the energy-scan fits); every data energy is a node.  Data
    energies more than `gap` eV apart form separate clusters (several edges, e.g. C K and O K, do not make the whole span
    between them fine); one cluster is the original single-range grid."""
    Ed = np.asarray(sorted(set(float(e) for e in Ed)))
    lo, hi = window or (np.floor(Ed[0]) - 20.0, np.ceil(Ed[-1]) + 30.0)
    cl = [[Ed[0], Ed[0]]]
    for e in Ed[1:]:
        if e - cl[-1][1] > gap:
            cl.append([e, e])
        else:
            cl[-1][1] = e
    parts = [[lo, hi], Ed]
    for a, b in cl:
        parts.append(np.arange(a - 1.0, b + 1.0 + step / 2, step))
    parts.append(np.arange(lo, cl[0][0] - 1.0, outer))
    for (a0, b0), (a1, b1) in zip(cl[:-1], cl[1:]):
        parts.append(np.arange(b0 + 1.0, a1 - 1.0, outer))
    parts.append(np.arange(cl[-1][1] + 1.0, hi + outer / 2, outer))
    E = np.unique(np.round(np.concatenate([np.atleast_1d(p) for p in parts]), 6))
    E = E[(E >= lo) & (E <= hi)]
    keep = np.concatenate([[True], np.diff(E) > 1e-3])          # drop near-duplicates
    keep |= np.isin(E, Ed)
    return E[keep]


def _gauss(x, mu, w):
    sg = w / FWHM2SIG
    g = np.exp(-0.5 * ((x - mu) / sg) ** 2)
    return g, g * (x - mu) / sg ** 2, g * (x - mu) ** 2 / (sg ** 3 * FWHM2SIG)


def tangent_error(mu, w, dmu, dw, x=None):
    """Max |exact − first-order| of a unit-height Gaussian for a shift dmu / width change dw,
    as a fraction of its height (the accuracy of the position / FWHM flexibility terms)."""
    x = np.linspace(mu - 4 * w, mu + 4 * w, 801) if x is None else x
    g, gm, gw = _gauss(x, mu, w)
    err = 0.0
    for s in (-1, 1):
        e1, _, _ = _gauss(x, mu + s * dmu, w)
        e2, _, _ = _gauss(x, mu, w + s * dw)
        err = max(err, np.abs(e1 - g - s * dmu * gm).max(), np.abs(e2 - g - s * dw * gw).max())
    return float(err)


def _kk_call(args):
    """(sld, isld) on the grid E for an isld curve x: kkcalc transform with the curve's end nodes
    spliced into the formula's tabulated tails.  Same maths as escan._kk_call, but without
    kkcalc's adaptive point insertion (curve_tolerance): that only adds output points between
    the nodes (all values at the nodes are identical) and on a fine 0.1 eV grid with curved
    Im it runs for minutes."""
    E, x, formula, density, window = args
    from NEXAFS import EnergytoWavelength, imag_SLD_to_real_SLD
    s4 = np.column_stack((E, np.zeros_like(E), x, EnergytoWavelength(E)))
    _, out = imag_SLD_to_real_SLD(s4, chemical_formula=formula, density=density,
                                  merge_points=list(window), curve_tolerance=None)
    m = (out[:, 0] >= E.min()) & (out[:, 0] <= E.max())
    o = np.asarray(out[m][:, :3], dtype=float)
    return np.interp(E, o[:, 0], o[:, 1]), np.interp(E, o[:, 0], o[:, 2])


def _single_thread():
    """Entered context limiting BLAS/OpenMP threads to 1 (caller calls __exit__)."""
    try:
        from threadpoolctl import threadpool_limits
        ctx = threadpool_limits(limits=1)
        ctx.__enter__()
        return ctx
    except Exception:                                   # threadpoolctl missing: best effort
        class _N:
            def __exit__(self, *a):
                return None
        return _N()


def _peak_model(project, pk):
    from . import nexafs as NX
    if "fit" in pk:
        fr = NX.load_fit(project, pk["fit"])
        if fr.get("signal") not in (None, "isld"):
            raise ValueError(f"nexafs fit '{pk['fit']}' was fitted to {fr['signal']}, not isld")
        return fr["fitted_model"], float(fr.get("energy_shift", 0.0))
    return NX.get_model(project, pk["model"]), 0.0


def _per_peak(v, name):
    return float(v.get(name, 0.0)) if isinstance(v, dict) else float(v)


def _fast_components(project, E, formula, window, names, have, shift, log, layer, cache):
    """dh / dmu / dw tables as  M·d  (M = grid-only KK response of the kkcalc fork, rsoxr_harness.kkresponse) with the
    Gaussian / derivative vectors d on the interior nodes: sld table = M_int d_int, isld table = d.  No kkcalc
    transform at all (the per-table path ran 3 per peak + 2 on the fine grid).  None → caller uses the per-table path
    (stock kkcalc or any failure)."""
    try:
        from .kkresponse import grid_matrix
        M, _ = grid_matrix(os.path.join(project.path, "optics"), E, formula, window)
    except ImportError:
        return None
    except Exception as e:
        log(f"[optics] fast KK response unavailable ({type(e).__name__}: {e}); using per-table transforms")
        return None
    comps = {}
    for n in names:
        p = have[n]
        mu, w = p["energy"]["value"], p["width"]["value"]
        g, gm, gw = _gauss(E + shift, mu, w)
        for kind, dvec in (("dh", g), ("dmu", gm), ("dw", gw)):
            dd = dvec.copy()
            dd[0] = dd[-1] = 0.0
            comps[coef_key(kind, n)] = (M[:, 1:-1] @ dd[1:-1], dd)
    log(f"[optics] {layer}: KK tables for {len(names)} peaks on {E.size} nodes "
        f"({E[0]:g}–{E[-1]:g} eV) from the response matrix (no kkcalc transforms)")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, keys=np.array(list(comps)),
             **{k + "_re": v[0] for k, v in comps.items()},
             **{k + "_im": v[1] for k, v in comps.items()})
    return comps


_HENKE_CACHE = {}


def _f2(Z, E):
    import kkcalc.data as kd
    tE, co = kd.calculate_asf([[Z, 1.0]])
    i = np.clip(np.searchsorted(tE, np.asarray(E, float), side="right") - 1, 0, len(tE) - 2)
    return np.array([float(np.ravel(kd.coeffs_to_ASF(float(e), co[j]))[0]) for e, j in zip(np.atleast_1d(E), np.atleast_1d(i))])


_K_NOMINAL = {6: 284.2, 7: 409.9, 8: 543.1, 9: 696.7}          # K-edge energies (eV) of C, N, O, F: where to look in f₂
_K_EDGE_CACHE = {}


def k_edge_energy(Z):
    """Energy of the K-edge step of element Z in the tabulated f₂ (largest jump within −2.2 / +3.8 eV of the nominal edge)."""
    if Z == 6:
        return _carbon_k_edge()
    if Z not in _K_NOMINAL:
        raise ValueError(f"no K-edge table entry for Z={Z} (have {sorted(_K_NOMINAL)})")
    if Z not in _K_EDGE_CACHE:
        nom = _K_NOMINAL[Z]
        Ef = np.arange(nom - 2.2, nom + 3.8, 0.01)
        _K_EDGE_CACHE[Z] = float(Ef[int(np.argmax(np.diff(_f2(Z, Ef)))) + 1])
    return _K_EDGE_CACHE[Z]


def f2_pre(Z, E):
    """Per-atom Henke f₂ on E and the same with the K shell extrapolated across the K edge (log-log fit below the edge, anchored
    0.5 eV under it, the finite-width ramp of the tabulated edge being avoided) → (f2, f2_pre).  Carbon: fit range 240 eV →
    edge−1; other elements 0.85·edge → edge−1."""
    E = np.asarray(E, float)
    f = _f2(Z, E)
    Ea = k_edge_energy(Z) - 0.5
    Ef = np.arange(240.0 if Z == 6 else 0.85 * Ea, Ea - 0.5, 1.0)
    pw = np.polyfit(np.log(Ef), np.log(np.maximum(_f2(Z, Ef), 1e-12)), 1)[0]
    below = float(_f2(Z, [Ea])[0])
    return f, np.where(E < Ea, f, below * (E / Ea) ** pw)


def f2_step(Z, E):
    """Per-atom K-shell step of element Z as a CONTINUOUS function of E: (post-edge f₂ continued below the edge) − (pre-edge f₂ continued
    above it).  The tabulated f₂ − f₂_pre vanishes below the tabulated edge and jumps at it; multiplied by the building block's own
    edge step S(E) — which can sit below the tabulated edge (the O K step of a fitted peak model lies ~4 eV under Henke's 543.1 eV) —
    that jump would appear as a spurious spike at the tabulated edge.  Above edge+3 eV the tabulated f₂ is used as is; below, a
    log-log continuation of the post-edge f₂ (fitted over edge+3 … edge+40 eV) anchored at edge+3 eV."""
    E = np.asarray(E, float)
    f, fp = f2_pre(Z, E)
    Ek = k_edge_energy(Z)
    a = Ek + 3.0
    Ef = np.arange(a, Ek + 40.0, 1.0)
    pw = np.polyfit(np.log(Ef), np.log(np.maximum(_f2(Z, Ef), 1e-12)), 1)[0]
    anchor = float(_f2(Z, [a])[0])
    post = np.where(E >= a, f, anchor * (E / a) ** pw)
    return post - fp


def edge_list(pk):
    """The absorption edges of an optics.peaks spec as a list of dicts (element, model|fit, shift, kk_ref, which, height, pos_flex,
    fwhm_flex, prefix): the recipe's `edges`, or the single legacy carbon edge from the top-level keys.  `prefix` is added to the
    peak names of multi-edge layers ('C.', 'O.') so coefficient keys stay unique; the legacy form has none."""
    if pk.get("edges"):
        return [{**e, "prefix": f"{e['element']}."} for e in pk["edges"]]
    ed = {k: pk[k] for k in ("model", "fit") if k in pk}
    ed.update(element="C", shift=pk["shift"], kk_ref=pk.get("kk_ref"), which=pk.get("which"), height=pk["height"],
              pos_flex=pk["pos_flex"], fwhm_flex=pk["fwhm_flex"], prefix="")
    return [ed]


def _carbon_k_edge():
    """Energy of the carbon K-edge step in the tabulated f₂ (largest jump between 282 and 288 eV)."""
    Ef = np.arange(282.0, 288.0, 0.01)
    f = _f2(6, Ef)
    return float(Ef[int(np.argmax(np.diff(f))) + 1])


def henke_isld(formula, E):
    """Tabulated (Henke) absorption of a formula per unit density, in SLD units (1e-6 Å⁻² per g/cm³):
    → (T(E), T_pre(E)); T_pre is T with the carbon K shell extrapolated across the edge (log-log fit of the carbon f₂ over
    240–283 eV), i.e. the absorption without the carbon 1s ionisation step.  Needs the kkcalc fork's data module."""
    import kkcalc.data as kd
    E = np.asarray(E, float)
    key = (formula, E.tobytes())
    hit = _HENKE_CACHE.get(key)
    if hit is not None:
        return hit
    st = kd.ParseChemicalFormula(formula)
    mass = kd.calculate_FormulaMass(st)
    k = 6.02214076e23 / mass * 1e-24 * 2.8179403262e-5 * 1e6          # N_A/M · (cm³→Å³) · r_e · (→1e-6)
    tot = np.zeros_like(E)
    pre = np.zeros_like(E)
    for Z, n in st:
        Z = int(Z)
        f = n * _f2(Z, E)
        tot += f
        if Z == 6:
            Ek = _carbon_k_edge()
            Ea = Ek - 0.5                                    # anchor well below the (finite-width) edge ramp
            Ef = np.arange(240.0, Ea - 0.5, 1.0)
            pw = np.polyfit(np.log(Ef), np.log(np.maximum(_f2(6, Ef), 1e-12)), 1)[0]      # log-log slope below the edge
            below = float(_f2(6, [Ea])[0])
            ext = n * below * (E / Ea) ** pw
            pre += np.where(E < Ea, f, ext)
        else:
            pre += f
    out = (k * tot, k * pre)
    if len(_HENKE_CACHE) > 64:
        _HENKE_CACHE.clear()
    _HENKE_CACHE[key] = out
    return out


def element_ratio(pk, ed):
    """r = (ρ·n_el/M)/(ρ₀·n_el0/M₀) of the edge element `ed['element']`: its atom density in the layer's composition (pk['kk'])
    relative to the composition its peak model was normalised to (ed['kk_ref']); 1 unless reference == 'composition'."""
    if pk.get("reference") != "composition" or pk.get("composition"):     # free composition: ratios are evaluated on the device
        return 1.0
    import kkcalc.data as kd
    Zel = {"C": 6, "N": 7, "O": 8, "F": 9}[ed["element"]]

    def nd(c):
        st = kd.ParseChemicalFormula(c["formula"])
        return c["density"] * sum(n for Z, n in st if int(Z) == Zel) / kd.calculate_FormulaMass(st)
    return nd(pk["kk"]) / nd(ed["kk_ref"])


def carbon_ratio(pk):
    """r_C of a single-edge (carbon) layer: see `element_ratio`."""
    return element_ratio(pk, edge_list(pk)[0])


def henke_edges(formula, E, elements):
    """Tabulated (Henke) absorption of a formula per unit density, in SLD units, split for the edge model: → (T_pre (E,), {el: D_el (E,)})
    with T_pre the absorption with the K shell of every element in `elements` extrapolated across its edge, and D_el = that
    element's own K-shell step (its tabulated f₂ minus the extrapolation) in the same units; T = T_pre + Σ D_el."""
    import kkcalc.data as kd
    E = np.asarray(E, float)
    st = kd.ParseChemicalFormula(formula)
    k = 6.02214076e23 / kd.calculate_FormulaMass(st) * 1e-24 * 2.8179403262e-5 * 1e6
    tp = np.zeros_like(E)
    D = {}
    sym = {6: "C", 7: "N", 8: "O", 9: "F"}
    for Z, n in st:
        Z = int(Z)
        if sym.get(Z) in elements:
            f, fp = f2_pre(Z, E)
            tp += k * n * fp
            D[sym[Z]] = k * n * f2_step(Z, E)
        else:
            tp += k * n * _f2(Z, E)
    for el in elements:
        D.setdefault(el, np.zeros_like(E))
    return tp, D


def edge_step_and_peaks(m, E, shift):
    """(S(E), Σ peaks(E)) of a peak model on the data axis (E_model = E + shift): S = the model's single edge as a unit step
    (erf, location / width), peaks = all model peaks at their fitted heights.  The shape ingredients of the composition-derived
    reference."""
    from . import nexafs as NX
    if len(m["edges"]) != 1:
        raise ValueError("reference='composition' needs a peak model with exactly one edge")
    _tot, comp = NX.evaluate(m, E + shift, components=True)
    ed = m["edges"][0]
    S = 0.5 * (1.0 + _erf((E + shift - ed["location"]["value"]) * 2 * np.log(2) / ed["width"]["value"]))
    names = {p["name"] for p in m["peaks"]}
    peaks = sum((v for k, v in comp.items() if k in names), np.zeros_like(E))
    return S, peaks


def model_reference(project, pk, Ed, log=print):
    """Reference table [E, Re, Im] of an optics layer whose reference IS the building block (peaks.reference='model'):
    isld(E) = the peak model (edges, baseline, peaks; E_model = E + shift) on the optics KK grid with the end nodes set to
    the formula's tabulated tails ∝ density; sld = density·a(E) + M_int·isld_int (grid response matrix + formula offsets,
    the escan convention).  Changing kk formula / density changes the optical constants (composition iteration).
    reference == 'composition': the baseline and edge step are replaced by the formula's tabulated absorption (see
    `henke_edges`), each edge's location / width shaping its step and its peaks scaled by `element_ratio`; with several
    edges (optics.peaks.edges, e.g. C K and O K) every edge contributes its own step and peaks."""
    from . import nexafs as NX
    from .kkresponse import response_arrays
    eds = edge_list(pk)
    E = kk_grid(Ed, pk["window"], pk["step"])
    f, d = pk["kk"]["formula"], pk["kk"]["density"]
    if pk.get("reference") == "composition":
        Tp, D = henke_edges(f, E, [e["element"] for e in eds])
        x = d * Tp
        msg = []
        for ed in eds:
            m, shift0 = _peak_model(project, ed)
            S, peaks = edge_step_and_peaks(m, E, shift0 + ed["shift"])
            rc = element_ratio(pk, ed)
            x = x + d * D[ed["element"]] * S + rc * peaks
            msg.append(f"r_{ed['element']} = {rc:.4f}")
        x = np.maximum(x, 1e-3)
        log(f"[optics] composition-derived levels: {', '.join(msg)}, pre-edge isld(E[0]) = {x[0]:.3f}, post-edge = {x[-1]:.3f}")
    else:
        m, shift0 = _peak_model(project, pk)
        x = np.maximum(NX.evaluate(m, E + shift0 + pk["shift"]), 1e-3)
    arr, info = response_arrays(os.path.join(project.path, "optics"), E, x, f, d, [E[0], E[-1]])
    src = " + ".join(str(e.get("model") or e.get("fit")) for e in eds)
    log(f"[optics] reference = building block {src} ({f} @ {d:g}): {info}")
    return np.column_stack([E, arr["s0"], arr["i0"]])


def _erf(x):
    from scipy.special import erf
    return erf(x)


def component_tables(project, recipe, layer, energies=None, log=print):
    """
    Tables and coefficient specs of one optics layer.

    → dict(tables = [(key, ndarray [E, Re, Im])],   key like 'c:scale', 'dh:p1', ...
           specs  = {key: float (fixed) | (lo, hi, start)},
           peaks  = {peak name: {...nominal values, tangent error...}},
           E      = KK grid)
    `energies` = the energies the model is evaluated at (default: all project energies;
    the KK grid always covers all of them so the tables do not depend on the subset).
    """
    l = recipe.layer(layer)
    o = l.optics
    Ed = sorted(set(float(e) for e in (project.energies if energies is None else energies))
                | set(float(e) for e in project.energies))
    base = project.material_array(l.material)[:, :3]
    if o.get("peaks") and o["peaks"].get("reference") in ("model", "composition") and not o["peaks"].get("composition"):
        base = model_reference(project, o["peaks"], Ed, log=log)
    tables, specs = [], {}

    def add(key, tab, spec):
        tables.append((key, tab))
        specs[key] = spec

    sc = o["scale"]
    add("c:scale", base, 1.0 if sc is None else (sc if isinstance(sc, float) else tuple(sc[:3]) + ((sc[3],) if not sc[3] else ())))
    for m in o["mix"]:
        c = m["coef"]
        add(coef_key("c", m["name"]), project.material_array(m["material"])[:, :3],
            c if isinstance(c, float) else tuple(c[:3]) + ((c[3],) if not c[3] else ()))
    info = {}
    E = None
    exact = None
    pk = o.get("peaks")
    if pk and pk.get("exact"):
        eds = edge_list(pk)
        legacy = not pk.get("edges")
        E = kk_grid(Ed, pk["window"], pk["step"])
        try:
            from .kkresponse import grid_matrix
            M, _ = grid_matrix(os.path.join(project.path, "optics"), E, pk["kk"]["formula"], [E[0], E[-1]])
        except ImportError:
            raise ValueError(f"layer {layer}: optics.peaks.exact needs the kkcalc fork (grid response matrix)") from None
        pl, models = [], []                                        # exact peaks over all edges; per-edge model data
        for k, ed in enumerate(eds):
            m, shift0 = _peak_model(project, ed)
            shift = shift0 + ed["shift"]
            names = ed["which"] or [p["name"] for p in m["peaks"]]
            have = {p["name"]: p for p in m["peaks"]}
            miss = [n for n in names if n not in have]
            if miss:
                raise ValueError(f"layer {layer}: peaks {miss} not in the peak model of the {ed['element']} edge "
                                 f"(has {sorted(have)})")
            rc = element_ratio(pk, ed)                             # 1 unless reference == 'composition' (fixed formula)
            models.append((ed, m, shift, names, have, rc))
            for n in names:                                        # legacy: model axis + one shift; edges: peaks moved to the data axis
                pl.append({"name": ed["prefix"] + n, "mu": float(have[n]["energy"]["value"]) - (0.0 if legacy else shift),
                           "w": float(have[n]["width"]["value"]), "h": float(have[n]["height"]["value"]) * rc, "edge": k})
        exact = ExactOptics(E, M[:, 1:-1], pl, models[0][2] if legacy else 0.0, base,
                            [(mm["name"], project.material_array(mm["material"])[:, :3]) for mm in o["mix"]],
                            o["shared"], keys=[], fixed={})
        rcs = [m_[5] for m_ in models]
        free = pk.get("composition")
        if free:                                                   # free density / stoichiometry: n:<El>, rho coefficients
            from .free_composition import CompositionBase
            cedges = []
            for ed, m, shift, names, have, rc in models:
                S_, pks_ = edge_step_and_peaks(m, E, shift)
                cedges.append({"element": ed["element"], "S": S_, "peaksum": pks_, "kk_ref": ed["kk_ref"]})
            exact.comp = CompositionBase(os.path.join(project.path, "optics"), E, [E[0], E[-1]], list(free["counts"]),
                                         cedges, M[:, 1:-1])
            spec_of = lambda v: float(v) if not isinstance(v, (list, tuple)) else tuple(float(t) for t in v)
            start = {}
            for el, v in free["counts"].items():
                add(coef_key("n", el), None, spec_of(v))
                start[el] = float(v if not isinstance(v, (list, tuple)) else v[2])
            add("rho", None, spec_of(free["density"]))
            d0 = free["density"]
            d0 = float(d0 if not isinstance(d0, (list, tuple)) else d0[2])
            nv = np.array([start[el] for el in exact.comp.symbols])
            rcs = list(exact.comp.ratios_np(nv, d0))                # peak-height ranges are set at the starting composition
        for (ed, m, shift, names, have, _), rc in zip(models, rcs):
            for n in names:
                h, w = have[n]["height"]["value"] * rc, have[n]["width"]["value"]
                hf, pf, wf = (_per_peak(ed[k], n) for k in ("height", "pos_flex", "fwhm_flex"))
                key = ed["prefix"] + n
                for kind, rng in (("dh", hf * h), ("pos", pf), ("fw", wf * w)):
                    if rng:
                        add(coef_key(kind, key), None, (-rng, rng, 0.0))
                info[key] = {"energy": have[n]["energy"]["value"] - shift, "model_energy": have[n]["energy"]["value"],
                             "width": w, "height": h, "height_frac": hf, "pos_flex": pf, "fwhm_flex": wf, "tangent_error": 0.0,
                             "edge": ed["element"]}
        tables = [(k, t) for k, t in tables if t is not None]
        log(f"[optics] {layer}: exact Gaussian peaks ({len(pl)}"
            + ("" if legacy else f"; edges {', '.join(e['element'] for e in eds)}")
            + f") on {E.size} KK nodes ({E[0]:g}–{E[-1]:g} eV)")
        return {"tables": tables, "specs": specs, "peaks": info, "E": E, "exact": exact}
    if pk:
        m, shift0 = _peak_model(project, pk)
        shift = shift0 + pk["shift"]
        E = kk_grid(Ed, pk["window"], pk["step"])
        names = pk["which"] or [p["name"] for p in m["peaks"]]
        have = {p["name"]: p for p in m["peaks"]}
        miss = [n for n in names if n not in have]
        if miss:
            raise ValueError(f"layer {layer}: peaks {miss} not in the peak model "
                             f"(has {sorted(have)})")
        key = hashlib.sha1(json.dumps(
            {"pk": pk, "peaks": {n: have[n] for n in names}, "shift": shift,
             "E": np.round(E, 4).tolist(), "base": np.round(base[::max(1, len(base) // 50)], 6).tolist()},
            sort_keys=True, default=float).encode()).hexdigest()[:14]
        cache = os.path.join(project.path, "optics", f"{layer}_{key}.npz")
        comps = None
        if os.path.exists(cache):
            r = np.load(cache)
            comps = {k: (r[k + "_re"], r[k + "_im"]) for k in r["keys"]}
        else:
            f, d = pk["kk"]["formula"], pk["kk"]["density"]
            win = [E[0], E[-1]]
            comps = _fast_components(project, E, f, win, names, have, shift, log, layer, cache)
        if comps is None:
            # per-table kkcalc transforms (stock kkcalc, or the fast response failed)
            # kkcalc's BLAS calls otherwise grab every core (user's 50 % CPU rule)
            _limit = _single_thread()
            x_seed = np.maximum(np.interp(E, base[:, 0], base[:, 2]), 1e-3)
            _, it = _kk_call((E, x_seed, f, d, win))
            x0 = x_seed.copy()
            x0[0], x0[-1] = it[0], it[-1]
            s0, i0 = _kk_call((E, x0, f, d, win))
            comps, dev = {}, 0.0
            for n in names:
                p = have[n]
                mu, w = p["energy"]["value"], p["width"]["value"]
                g, gm, gw = _gauss(E + shift, mu, w)
                for kind, dvec in (("dh", g), ("dmu", gm), ("dw", gw)):
                    dd = dvec.copy()
                    dd[0] = dd[-1] = 0.0
                    s, i = _kk_call((E, x0 + dd, f, d, win))
                    comps[coef_key(kind, n)] = (s - s0, i - i0)
                    dev = max(dev, float(np.abs((i - i0) - dd).max()))
            _limit.__exit__(None, None, None)
            log(f"[optics] {layer}: KK tables for {len(names)} peaks on {E.size} nodes "
                f"({E[0]:g}–{E[-1]:g} eV); max |ΔIm − d| = {dev:.1e}")
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, keys=np.array(list(comps)),
                     **{k + "_re": v[0] for k, v in comps.items()},
                     **{k + "_im": v[1] for k, v in comps.items()})
        for n in names:
            p = have[n]
            mu, w, h = p["energy"]["value"], p["width"]["value"], p["height"]["value"]
            hf = _per_peak(pk["height"], n)
            pf = _per_peak(pk["pos_flex"], n)
            wf = _per_peak(pk["fwhm_flex"], n)
            hmax = h * (1.0 + hf)
            terms = {}
            if hf:
                terms["dh"] = (-hf * h, hf * h, 0.0)
            if pf:
                terms["dmu"] = (-pf * hmax, pf * hmax, 0.0)
            if wf:
                terms["dw"] = (-wf * w * hmax, wf * w * hmax, 0.0)
            for kind, spec in terms.items():
                k = coef_key(kind, n)
                add(k, np.column_stack([E, *comps[k]]), spec)
            info[n] = {"energy": mu - shift, "model_energy": mu, "width": w, "height": h,
                       "height_frac": hf, "pos_flex": pf, "fwhm_flex": wf,
                       "tangent_error": tangent_error(mu, w, pf, wf * w) if (pf or wf) else 0.0}
            if info[n]["tangent_error"] > 0.05:
                log(f"[optics] WARNING {layer} {n}: first-order position/FWHM terms are "
                    f"{100 * info[n]['tangent_error']:.0f}% off at the flex limits "
                    f"(peak FWHM {w:g} eV, ±{pf:g} eV, ±{100 * wf:g}%) — reduce the flex")
    return {"tables": tables, "specs": specs, "peaks": info, "E": E}


def attach_recipe_optics(project, recipe, objectives, energies, log=print):
    """
    Attach every optics layer of `recipe` to the per-energy objectives
    (dict {energy: Objective}).  Coefficient Parameters are ONE object per
    coefficient when the layer's optics are shared, else one per energy.
    → {"shared": {(layer, key): Parameter}, "info": {layer: peak info}}
    """
    shared_out, info = {}, {}
    for l in recipe.layers:
        if not l.optics:
            continue
        comp = component_tables(project, recipe, l.name, energies, log=log)
        info[l.name] = comp["peaks"]
        shared = {}
        for e in energies:
            coefs = {}
            for key, spec in comp["specs"].items():
                if l.optics["shared"]:
                    if key not in shared:
                        shared[key] = make_coefficient(f"{l.name} - {key}", spec)
                    coefs[key] = shared[key]
                else:
                    coefs[key] = make_coefficient(f"{l.name} - {key}", spec)
            if comp.get("exact") is not None:
                ex = comp["exact"]
                ex.keys = list(comp["specs"])
                ex.fixed = {k: float(c) for k, c in coefs.items() if not isinstance(c, Parameter)}
                attach_exact(objectives[e].model.structure, l.name, ex, coefs, e)
            else:
                attach(objectives[e].model.structure, l.name, comp["tables"], coefs, e)
        for key, c in shared.items():
            if isinstance(c, Parameter):
                shared_out[(l.name, key)] = c
    return {"shared": shared_out, "info": info}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def free_composition_values(pk, values, layer):
    """({El: count}, density) of a free-composition layer from fitted coefficient values {parameter name: value} (the
    fixed ones from the recipe)."""
    fc = pk["composition"]
    pick = lambda spec, key: float(values.get(f"{layer} - {key}", spec if not isinstance(spec, list) else spec[2]))
    return {el: pick(v, f"n:{el}") for el, v in fc["counts"].items()}, pick(fc["density"], "rho")


def free_carbon_ratio(pk, values, layer, ed=None):
    """r of a free-composition layer's edge element (default the single carbon edge) at the fitted counts / density (see
    `element_ratio`); `ed` = an entry of `edge_list(pk)`."""
    import kkcalc.data as kd
    ed = ed or edge_list(pk)[0]
    el = ed["element"]
    Zel = {"C": 6, "N": 7, "O": 8, "F": 9}[el]
    counts, rho = free_composition_values(pk, values, layer)
    M = sum(n * float(kd.calculate_FormulaMass(kd.ParseChemicalFormula(e))) for e, n in counts.items())
    st = kd.ParseChemicalFormula(ed["kk_ref"]["formula"])
    ref = ed["kk_ref"]["density"] * sum(n for Z, n in st if int(Z) == Zel) / kd.calculate_FormulaMass(st)
    return (rho * counts.get(el, 0.0) / M) / ref if el in counts else 1.0


def effective_peaks(project, recipe, values):
    """
    Effective building-block peaks of every optics layer from fitted coefficient
    values {parameter name: value}:  height = c_scale·h₀ + dh,  shift = dmu / height,
    ΔFWHM = dw / height  (the tangent terms carry height × shift).  Flags a position or
    FWHM change beyond its configured limit (the limit is on the coefficient bound, so a
    small effective height can exceed it) and a first-order error above 5 %.  Multi-edge layers list the peaks of every edge
    under '<El>.<peak>'.
    → {layer: {peak: row}}
    """
    out = {}
    for l in recipe.layers:
        pk = l.optics and l.optics.get("peaks")
        if not pk:
            continue
        sc = l.optics["scale"]
        c0 = values.get(f"{l.name} - c:scale", 1.0 if sc is None else (sc if isinstance(sc, float) else sc[2]))
        rows = {}
        for ed in edge_list(pk):
            m, shift0 = _peak_model(project, ed)
            names = ed["which"] or [p["name"] for p in m["peaks"]]
            have = {p["name"]: p for p in m["peaks"]}
            rcv = element_ratio(pk, ed)
            if pk.get("composition"):                              # free composition: r from the fitted n:<El> / rho
                rcv = free_carbon_ratio(pk, values, l.name, ed)
            for n in names:
                p = have[n]
                key = ed["prefix"] + n
                mu, w, h = p["energy"]["value"], p["width"]["value"], p["height"]["value"] * rcv
                g = lambda kind: float(values.get(f"{l.name} - {coef_key(kind, key)}", 0.0))
                heff = c0 * h + g("dh")
                pf, wf = _per_peak(ed["pos_flex"], n), _per_peak(ed["fwhm_flex"], n)
                if pk.get("exact"):                               # coefficients are the shift / FWHM change themselves
                    dmu_eff, dw_eff = g("pos"), g("fw")
                    rows[key] = {"energy": mu - shift0 - ed["shift"], "height_ref": c0 * h, "height": heff,
                                 "dmu": dmu_eff, "dwidth": dw_eff, "width": w + dw_eff, "pos_flex": pf, "fwhm_flex": wf * w,
                                 "tangent_error": 0.0,
                                 "at_limit": bool((pf and abs(dmu_eff) > pf * 0.999) or (wf and abs(dw_eff) > wf * w * 0.999))}
                    continue
                dmu_eff = g("dmu") / heff if abs(heff) > 1e-12 else np.nan
                dw_eff = g("dw") / heff if abs(heff) > 1e-12 else np.nan
                rows[key] = {"energy": mu - shift0 - ed["shift"], "height_ref": c0 * h, "height": heff,
                             "dmu": dmu_eff, "dwidth": dw_eff, "width": w + dw_eff,
                             "pos_flex": pf, "fwhm_flex": wf * w,
                             "tangent_error": tangent_error(mu, w, abs(dmu_eff) if np.isfinite(dmu_eff) else 0.0,
                                                            abs(dw_eff) if np.isfinite(dw_eff) else 0.0),
                             "at_limit": bool((pf and abs(dmu_eff) > pf * 1.001)
                                              or (wf and abs(dw_eff) > wf * w * 1.001))}
        out[l.name] = rows
    return out


def format_effective(eff):
    lines = []
    for layer, rows in eff.items():
        lines.append(f"{layer} building-block peaks (energy axis of the data):")
        lines.append("  peak   E0 [eV]   height (ref → fit)   shift [eV]   FWHM [eV] (Δ)     1st-order err")
        for n, r in rows.items():
            flag = "  <-- beyond the flex limit" if r["at_limit"] else (
                "  <-- tangent error > 5 %" if r["tangent_error"] > 0.05 else "")
            lines.append(f"  {n:5s} {r['energy']:8.2f}   {r['height_ref']:7.3f} → {r['height']:7.3f}   "
                         f"{r['dmu']:+8.3f}     {r['width']:6.3f} ({r['dwidth']:+.3f})     "
                         f"{100 * r['tangent_error']:4.1f} %{flag}")
    return "\n".join(lines)
