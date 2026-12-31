"""
gpu_global.py
-------------
Fast χ² for energy-linked global fits.

gpu_reflect.GlobalModelsBatchBuilder assembles every energy's slab arrays in
NumPy and calls the GPU once per energy — ~45 s per 500-member generation for
28 energies × 340 parameters.  Here the global parameter vector is gathered
onto the per-energy layout (n_energies, popsize, n_free) with one index array
and handed to ModelsBatchBuilder's fused, jitted kernel (the path the
per-energy CMA-ES uses), then summed over energies.
"""

import numpy as np


class FastGlobalFitness:
    """
    g: dict from FitProject.build_global.  All energies must share one free-
    parameter layout (true for recipe-built objectives: same layers, same
    vary flags).  fitness(pop (P, n_global)) → total χ² (P,).
    """

    def __init__(self, g, normalize_by_n_q=False, chunk=250, f32=True):
        import jax
        import jax.numpy as jnp
        from .lm import enable_compile_cache
        enable_compile_cache()          # the jitted generation block is then reused across runs of the same problem
        from gpu_reflect import ModelsBatchBuilder, extract_free_params, get_bounds_array
        objs, elist = g["objectives"], g["energy_list"]
        gparams = list(g["global_objective"].varying_parameters())
        gid = {id(p): i for i, p in enumerate(gparams)}
        local = [extract_free_params(o) for o in objs]
        role = lambda n: n.split("@")[0]               # thickness shared per energy group: 'SOC - thick@C' / '@O' are the same role
        sigs = [tuple(role(p.name) for p in l) for l in local]
        # energies with one free-parameter layout are batched together; groups with different layouts (e.g. per-energy
        # SiO2 offsets on the oxygen data only) get their own batch builder, and their fitness / residuals are summed / joined
        order = []
        for s_ in sigs:
            if s_ not in order:
                order.append(s_)
        self.n_global = len(gparams)
        self.param_names = [p.name for p in gparams]
        self.bounds = get_bounds_array(gparams)
        idx_all = [[gid[id(p)] for p in l] for l in local]
        self.parts = []
        for sg in order:
            ix = [i for i, s_ in enumerate(sigs) if s_ == sg]
            idx = np.array([idx_all[i] for i in ix], dtype=np.int32)
            # float32 Abeles, as the per-energy CMA-ES uses (fp64 is a small fraction of fp32 throughput on these
            # GPUs); reported χ² always comes from refnx in float64
            mb = ModelsBatchBuilder({elist[i]: objs[i] for i in ix}, [elist[i] for i in ix],
                                    use_f32_abeles=f32, normalize_by_n_q=normalize_by_n_q)
            self.parts.append({"ix": ix, "idx": idx, "idx_j": jnp.asarray(idx), "mb": mb})
        self.energy_order = [i for pt in self.parts for i in pt["ix"]]      # residual / n_q order (partition by partition)
        first = self.parts[0]
        self.mb, self.idx, self._idx_j = first["mb"], first["idx"], first["idx_j"]     # single-layout callers
        if len(self.parts) == 1:
            self.idx = np.array(idx_all, dtype=np.int32)

        def make_fit(pt):
            idx_j, mb = pt["idx_j"], pt["mb"]

            # gather in its own jit; χ² kernels as the per-energy CMA-ES calls them
            @jax.jit
            def _gather(pop):                    # (P, G) → (E, P, n_free)
                return jnp.transpose(pop[:, idx_j], (1, 0, 2))

            def fit(pop):
                # population chunks bound the smeared (E, chunk, n_quad_q) complex intermediates
                # (fp64 at 500 × 28 energies ran out of GPU memory)
                out = [jnp.sum(mb.fitness_jax(_gather(pop[i:i + chunk])), axis=0)
                       for i in range(0, pop.shape[0], chunk)]
                return jnp.concatenate(out)
            return fit

        fits = [make_fit(pt) for pt in self.parts]

        def _fit(pop):
            tot = fits[0](pop)
            for f in fits[1:]:
                tot = tot + f(pop)
            return tot

        self._fit = _fit

    def points_per_energy(self):
        """Unmasked data points per energy, in residual order (partition by partition)."""
        return np.concatenate([np.asarray(pt["mb"]._mask_gpu).sum(axis=1) for pt in self.parts])

    def residual_weights(self, normalize=True):
        """Per-element weight of `residual_jax()` (1/√n_q of the owning energy when normalize, else 1), same length as the residual."""
        out = []
        for pt in self.parts:
            m = np.asarray(pt["mb"]._mask_gpu)
            nq = m.sum(axis=1)
            w = 1.0 / np.sqrt(np.maximum(nq, 1)) if normalize else np.ones(len(nq))
            out.append(np.repeat(w, m.shape[1]))
        return np.concatenate(out)

    def residual_jax(self):
        """→ r(x): (n_global,) → (Σ_energies max_nq,) weighted residuals of the same χ² (Σ r² = fitness), masked points = 0,
        in float64 (the Parratt kernel of the fp64 path), for one parameter vector — the input of the on-device
        Levenberg–Marquardt (`rsoxr_harness.lm`).  Smeared / unsmeared × log / linear as the objectives dictate.
        Residual order: partition by partition (= energy order for a single free-parameter layout)."""
        fns = [self._residual_part(pt) for pt in self.parts]
        if len(fns) == 1:
            return fns[0]
        import jax.numpy as jnp
        return lambda x: jnp.concatenate([f(x) for f in fns])

    def _residual_part(self, pt):
        import jax
        import jax.numpy as jnp
        from jax import vmap
        import gpu_reflect as GR
        mb, idx_j = pt["mb"], pt["idx_j"]
        # the un-jitted scatter: a nested jit keeps its closed-over arrays inside its own jaxpr, out of reach of the hoisting
        # in `lm_fit` (every new density / formula would then be a new compiled program)
        scatter = getattr(mb._scatter_fn, "__wrapped__", mb._scatter_fn)
        m = mb._mask_gpu
        smear, log = mb.use_smearing, mb.use_log
        if smear:
            def model(qq, combo, lay, sc, bk):
                return GR._jabeles_smeared_pos(qq, combo, lay, sc, bk)
        else:
            def model(qq, combo, lay, sc, bk):
                return GR._jabeles_pos(qq, lay, sc, bk)

        def one(q, combo, y, ye, mk, lay, sc, bk):
            mod = model(q, combo, lay, sc, bk)
            if log:
                mod = jnp.log10(jnp.maximum(mod, 1e-100))
            return mk * (y - mod) / ye

        q = mb._q_quad_pad_gpu if smear else mb._q_pad_gpu
        y, ye = (mb._y_log_pad_gpu, mb._y_err_log_pad_gpu) if log else (mb._y_pad_gpu, mb._y_err_pad_gpu)
        combo = mb._combo_gpu if smear else jnp.zeros(1)

        def residual(x):
            pop = jnp.transpose(x[None, :][:, idx_j], (1, 0, 2))             # (E, 1, n_free)
            layers, scale, bkg = scatter(pop)
            r = vmap(one, in_axes=(0, None, 0, 0, 0, 0, 0, 0))(q, combo, y, ye, m, layers[:, 0], scale[:, 0], bkg[:, 0])
            return r.reshape(-1)
        return residual

    def fitness_jax(self, pop):
        return self._fit(pop)

    def fitness(self, pop):
        import jax.numpy as jnp
        return np.asarray(self._fit(jnp.asarray(pop, dtype=jnp.float64)))
