"""
free_composition.py
-------------------
Free density / stoichiometry for building-block optics layers (``optics.peaks.composition``), evaluated on the device.

The fixed-composition route (``peaks.reference = "composition"`` with a ``kk`` formula and density) builds the layer's
reference optical constants once per (formula, density) on the CPU.  Here the atom counts n_i and the density ρ are
fit coefficients (``n:<El>``, ``rho``) and the base optical constants at the data energies are computed inside the
jitted model from per-element tables that are built once and cached:

    T(E)  = k₀/M · Σ n_i f₂,i(E)           tabulated (Henke) absorption per unit density, M = Σ n_i m_i
    T_pre = same with the K shell of every edge element extrapolated across its edge
    x(E)  = ρ·[T_pre + Σ_k (k₀/M)·n_k·(f₂,k − f₂,k,pre)·S_k(E)] + Σ_k r_k·peaks_k(E)     interior imaginary SLD
            (k = the layer's absorption edges, e.g. C K and O K; S_k = the edge step of peak model k)
    ends  : x = ρ·ai_ends(formula),  ai_ends = Σ n_i m_i ai_ends,i / M      (kkcalc offsets, linear in the counts)
    re(E) = ρ·a(E) + M_int·x_int,    a = Σ n_i m_i a_i / M               (kkcalc offsets, linear in the counts)
    r_k   = (ρ n_k/M) / (ρ₀ n_k0/M₀)                                      peak heights ∝ atom density of edge element k

The kkcalc offsets a_i, ai_ends,i are exactly linear in the atom counts (formula offsets = Σ n_i m_i a_i / M, checked to
4e-11), so kkcalc runs once per ELEMENT (≈0.2–0.8 s, cached) and any composition is algebra.  Only the ratios n_i/n_j and ρ
matter (scaling all counts changes nothing): fix at least one count.
"""
import os

import numpy as np

N_A = 6.02214076e23
R_E = 2.8179403262e-5                                     # Å
K0 = N_A * 1e-24 * R_E * 1e6                              # SLD (1e-6 Å⁻²) per (g/cm³)·f / (g/mol)


def element(symbol):
    """→ (Z, atomic mass g/mol) of an element symbol."""
    import kkcalc.data as kd
    st = kd.ParseChemicalFormula(symbol)
    if len(st) != 1 or float(st[0][1]) != 1.0:
        raise ValueError(f"'{symbol}' is not a single element symbol")
    return int(st[0][0]), float(kd.calculate_FormulaMass(st))


def element_f2(Z, E, k_edge=None, edge=None):
    """Per-atom Henke f₂ on the grid E and its K-shell-free version (log-log extrapolation across the K edge, anchored 0.5 eV
    below it; identical to `optics.henke_isld` for carbon) → (f2, f2_pre).  Only elements that carry an edge of the layer's
    building block get an extrapolation (edge=True; default: carbon, the single-edge behaviour); others have f2_pre = f2."""
    from .optics import _f2, f2_pre
    E = np.asarray(E, float)
    if edge is None:
        edge = (Z == 6)
    if not edge:
        f = _f2(Z, E)
        return f, f.copy()
    return f2_pre(Z, E)


class CompositionBase:
    """Per-element tables of a layer on its KK grid and the algebra above (NumPy and JAX)."""

    def __init__(self, cache_dir, E, window, symbols, edges, Mint):
        """edges: [{"element": "C", "S": unit step (N,), "peaksum": Σ model peaks (N,), "kk_ref": {formula, density}}, ...] — the
        absorption edges of the layer's building block (one per peak model); every edge element must be in `symbols`."""
        from .kkresponse import formula_offsets, grid_matrix
        self.E = np.asarray(E, float)
        self.symbols = list(symbols)
        info = [element(s) for s in self.symbols]
        self.Z = [z for z, _ in info]
        self.m = np.array([m for _, m in info])
        self.edge_el = []
        for ed in edges:
            if ed["element"] not in self.symbols:
                raise ValueError(f"edge element {ed['element']} is not in the composition counts {self.symbols}")
            self.edge_el.append(self.symbols.index(ed["element"]))
        f2 = [element_f2(z, self.E, edge=(i in self.edge_el)) for i, z in enumerate(self.Z)]
        self.F2 = np.array([f[0] for f in f2])                      # (n_el, N) per atom
        self.F2pre = np.array([f[1] for f in f2])
        M, _ = grid_matrix(cache_dir, self.E, self.symbols[0], window)
        xs = np.maximum(np.interp(self.E, [self.E[0], self.E[-1]], [2.0, 4.0]), 1e-3)
        offs = [formula_offsets(cache_dir, self.E, s, 1.0, xs, window, M)[:2] for s in self.symbols]
        self.A = np.array([o[0] for o in offs])                      # (n_el, N) per unit density, single-atom formula
        self.Aends = np.array([o[1] for o in offs])                  # (n_el, 2)
        self.S = np.array([np.asarray(ed["S"], float) for ed in edges])                  # (n_edges, N)
        self.peaksum = np.array([np.asarray(ed["peaksum"], float) for ed in edges])      # (n_edges, N)
        from .optics import f2_step
        self.D = np.array([f2_step(self.Z[i], self.E) for i in self.edge_el])             # (n_edges, N) per-atom K-shell step (continuous, see f2_step)
        self.Mint = np.asarray(Mint, float)                          # (N, N-2)
        self.kk_refs = [dict(ed["kk_ref"]) for ed in edges]
        self.rc0 = np.array([self._ref_density(ed["kk_ref"], ed["element"]) for ed in edges])    # (n_edges,)
        self.n_edges = len(edges)
        self._jax = None

    @staticmethod
    def _ref_density(kk_ref, el):
        """ρ₀·n_el/M of the composition a peak model was normalised to (atoms of the edge element per volume, in mol/cm³)."""
        import kkcalc.data as kd
        st = kd.ParseChemicalFormula(kk_ref["formula"])
        n = sum(c for Z, c in st if int(Z) == element(el)[0])
        return kk_ref["density"] * n / kd.calculate_FormulaMass(st)

    # -- NumPy -------------------------------------------------------------------
    def ratios_np(self, n, rho):
        """r_k = (ρ n_el,k / M) / (ρ₀ n_el,k0 / M₀) per edge, (n_edges,)."""
        n = np.asarray(n, float)
        M = float(n @ self.m)
        return np.array([rho * n[i] / M for i in self.edge_el]) / self.rc0

    def base_np(self, n, rho):
        """n (n_el,), ρ → (s0 (N,), i0 (N,), r (n_edges,)): the full reference optical constants of this composition."""
        n = np.asarray(n, float)
        M = float(n @ self.m)
        Tp = K0 / M * (n @ self.F2pre)
        step = sum((K0 / M * n[i] * self.D[k] * self.S[k] for k, i in enumerate(self.edge_el)), np.zeros_like(Tp))
        rc = self.ratios_np(n, rho)
        x = np.maximum(rho * (Tp + step) + rc @ self.peaksum, 1e-3)
        w = n * self.m / M
        ends = w @ self.Aends
        x[0], x[-1] = rho * ends[0], rho * ends[1]
        s0 = rho * (w @ self.A) + self.Mint @ x[1:-1]
        return s0, x, rc

    # -- JAX ---------------------------------------------------------------------
    def _static(self):
        import jax.numpy as jnp
        if self._jax is None:                                        # NumPy → device once; nothing traced is cached
            self._jax = {k: np.asarray(v) for k, v in dict(m=self.m, F2pre=self.F2pre, A=self.A, Aends=self.Aends,
                                                         S=self.S, D=self.D, peaksum=self.peaksum,
                                                         rc0=self.rc0).items()}
        return {k: jnp.asarray(v) for k, v in self._jax.items()}

    def base_jax(self, n, rho, nodes, Mrows):
        """n (P, n_el), ρ (P,), nodes (m,) indices, Mrows (m, N-2) = Mint[nodes] → (re (P, m), im (P, m), r (P, n_edges)) at the nodes."""
        import jax.numpy as jnp
        s = self._static()
        M = n @ s["m"]
        sc = K0 / M[:, None]
        Tp = sc * (n @ s["F2pre"])
        ne = n[:, jnp.asarray(self.edge_el)]                         # (P, n_edges) counts of the edge elements
        step = sc * ((ne[:, :, None] * (s["D"] * s["S"])[None, :, :]).sum(1))
        rc = (rho[:, None] * ne / M[:, None]) / s["rc0"][None, :]    # (P, n_edges)
        x = jnp.maximum(rho[:, None] * (Tp + step) + rc @ s["peaksum"], 1e-3)
        w = n * s["m"][None, :] / M[:, None]
        ends = w @ s["Aends"]
        x = x.at[:, 0].set(rho * ends[:, 0]).at[:, -1].set(rho * ends[:, 1])
        a_nodes = (w @ s["A"])[:, nodes]
        re = rho[:, None] * a_nodes + x[:, 1:-1] @ Mrows.T
        return re, x[:, nodes], rc
