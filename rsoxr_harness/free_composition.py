"""
free_composition.py
-------------------
Free density / stoichiometry for building-block optics layers (``optics.peaks.composition``), evaluated on the device.

The fixed-composition route (``peaks.reference = "composition"`` with a ``kk`` formula and density) builds the layer's
reference optical constants once per (formula, density) on the CPU.  Here the atom counts n_i and the density ρ are
fit coefficients (``n:<El>``, ``rho``) and the base optical constants at the data energies are computed inside the
jitted model from per-element tables that are built once and cached:

    T(E)  = k₀/M · Σ n_i f₂,i(E)           tabulated (Henke) absorption per unit density, M = Σ n_i m_i
    T_pre = same with the carbon K shell extrapolated across the edge
    x(E)  = ρ·[T_pre + (T − T_pre)·S(E)] + r_C·peaks(E)        interior imaginary SLD (S = the peak model's edge step)
    ends  : x = ρ·ai_ends(formula),  ai_ends = Σ n_i m_i ai_ends,i / M      (kkcalc offsets, linear in the counts)
    re(E) = ρ·a(E) + M_int·x_int,    a = Σ n_i m_i a_i / M               (kkcalc offsets, linear in the counts)
    r_C   = (ρ n_C/M) / (ρ₀ n_C0/M₀)                                      peak heights ∝ carbon atom density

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


def element_f2(Z, E, k_edge=None):
    """Per-atom Henke f₂ on the grid E and its carbon-K-shell-free version (log-log extrapolation across the edge for Z = 6,
    anchored 0.5 eV below it; identical to `optics.henke_isld`) → (f2, f2_pre)."""
    from .optics import _f2, _carbon_k_edge
    E = np.asarray(E, float)
    f = _f2(Z, E)
    if Z != 6:
        return f, f.copy()
    Ek = _carbon_k_edge() if k_edge is None else k_edge
    Ea = Ek - 0.5
    Ef = np.arange(240.0, Ea - 0.5, 1.0)
    pw = np.polyfit(np.log(Ef), np.log(np.maximum(_f2(6, Ef), 1e-12)), 1)[0]
    below = float(_f2(6, [Ea])[0])
    return f, np.where(E < Ea, f, below * (E / Ea) ** pw)


class CompositionBase:
    """Per-element tables of a layer on its KK grid and the algebra above (NumPy and JAX)."""

    def __init__(self, cache_dir, E, window, symbols, S, peaksum, Mint, kk_ref, nodes_of=None):
        from .kkresponse import formula_offsets, grid_matrix
        self.E = np.asarray(E, float)
        self.symbols = list(symbols)
        info = [element(s) for s in self.symbols]
        self.Z = [z for z, _ in info]
        self.m = np.array([m for _, m in info])
        f2 = [element_f2(z, self.E) for z in self.Z]
        self.F2 = np.array([f[0] for f in f2])                      # (n_el, N) per atom
        self.F2pre = np.array([f[1] for f in f2])
        M, _ = grid_matrix(cache_dir, self.E, self.symbols[0], window)
        xs = np.maximum(np.interp(self.E, [self.E[0], self.E[-1]], [2.0, 4.0]), 1e-3)
        offs = [formula_offsets(cache_dir, self.E, s, 1.0, xs, window, M)[:2] for s in self.symbols]
        self.A = np.array([o[0] for o in offs])                      # (n_el, N) per unit density, single-atom formula
        self.Aends = np.array([o[1] for o in offs])                  # (n_el, 2)
        self.S = np.asarray(S, float)
        self.peaksum = np.asarray(peaksum, float)
        self.Mint = np.asarray(Mint, float)                          # (N, N-2)
        self.iC = self.symbols.index("C") if "C" in self.symbols else None
        self.kk_ref = dict(kk_ref)                                   # {"formula", "density"}: the peak model's composition
        self.rc0 = self._ref_carbon_density()
        self._jax = None

    def _ref_carbon_density(self):
        import kkcalc.data as kd
        st = kd.ParseChemicalFormula(self.kk_ref["formula"])
        nC = sum(n for Z, n in st if int(Z) == 6)
        return self.kk_ref["density"] * nC / kd.calculate_FormulaMass(st)

    # -- NumPy -------------------------------------------------------------------
    def base_np(self, n, rho):
        """n (n_el,), ρ → (s0 (N,), i0 (N,), r_C): the full reference optical constants of this composition."""
        n = np.asarray(n, float)
        M = float(n @ self.m)
        T = K0 / M * (n @ self.F2)
        Tp = K0 / M * (n @ self.F2pre)
        rc = 1.0 if self.iC is None else (rho * n[self.iC] / M) / self.rc0
        x = np.maximum(rho * (Tp + (T - Tp) * self.S) + rc * self.peaksum, 1e-3)
        w = n * self.m / M
        ends = w @ self.Aends
        x[0], x[-1] = rho * ends[0], rho * ends[1]
        s0 = rho * (w @ self.A) + self.Mint @ x[1:-1]
        return s0, x, rc

    # -- JAX ---------------------------------------------------------------------
    def _static(self):
        import jax.numpy as jnp
        if self._jax is None:                                        # NumPy → device once; nothing traced is cached
            self._jax = {k: np.asarray(v) for k, v in dict(m=self.m, F2=self.F2, F2pre=self.F2pre, A=self.A, Aends=self.Aends,
                                                         S=self.S, peaksum=self.peaksum).items()}
        return {k: jnp.asarray(v) for k, v in self._jax.items()}

    def base_jax(self, n, rho, nodes, Mrows):
        """n (P, n_el), ρ (P,), nodes (m,) indices, Mrows (m, N-2) = Mint[nodes] → (re (P, m), im (P, m), r_C (P,)) at the nodes."""
        import jax.numpy as jnp
        s = self._static()
        M = n @ s["m"]
        sc = K0 / M[:, None]
        T = sc * (n @ s["F2"])
        Tp = sc * (n @ s["F2pre"])
        rc = jnp.ones_like(rho) if self.iC is None else (rho * n[:, self.iC] / M) / self.rc0
        x = jnp.maximum(rho[:, None] * (Tp + (T - Tp) * s["S"][None, :]) + rc[:, None] * s["peaksum"][None, :], 1e-3)
        w = n * s["m"][None, :] / M[:, None]
        ends = w @ s["Aends"]
        x = x.at[:, 0].set(rho * ends[:, 0]).at[:, -1].set(rho * ends[:, 1])
        a_nodes = (w @ s["A"])[:, nodes]
        re = rho[:, None] * a_nodes + x[:, 1:-1] @ Mrows.T
        return re, x[:, nodes], rc
