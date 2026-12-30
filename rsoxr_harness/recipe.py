"""
recipe.py
---------
Declarative, JSON-serialisable model recipes and the derivation ops used to
build "Model N+1 = Model N + change".

A ModelRecipe is everything generate_batch_models needs except the data and
the tabulated SLD arrays:

    layers      – top → bottom (this list IS layer_order)
    instrument  – scale / bkg / dq settings

Each LayerSpec names the *material* whose tabulated SLD seeds it, so several
layers can share one source (e.g. SOG2 → SOG) without duplicating arrays.
"""

import copy
import hashlib
import json

import numpy as np
from dataclasses import dataclass, field, asdict, fields


# ---------------------------------------------------------------------------
# Bound helpers
# ---------------------------------------------------------------------------

def _bound(b):
    """Normalise a (lo, hi, vary) bound from JSON lists / tuples."""
    if b is None:
        return None
    lo, hi, vary = b
    return (float(lo), float(hi), bool(vary))


def _offset(d):
    """Normalise an sld_offset dict {'real': (lo, hi, vary), 'imag': ...}."""
    if d is None:
        return None
    return {k: _bound(v) for k, v in d.items() if v is not None}


def pm(value, vary=True):
    """'±value' → (-value, value, vary)."""
    return (-float(value), float(value), bool(vary))


def pm_offset(real, imag=None, vary=True):
    """'SLD ±real (imag ±imag)' → sld_offset dict.  imag defaults to real."""
    imag = real if imag is None else imag
    return {"real": pm(real, vary), "imag": pm(imag, vary)}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

_BOUND_FIELDS = ("thickness_bounds", "roughness_bounds",
                 "sld_real_bounds", "sld_imag_bounds")


def _coef_spec(x, what):
    """Coefficient spec → float (fixed) | [lo, hi, start, vary]."""
    if x is None:
        return None
    if isinstance(x, dict):
        x = [x["lo"], x["hi"], x["start"], x.get("vary", True)]
    if isinstance(x, (int, float)):
        return float(x)
    x = list(x)
    if len(x) not in (3, 4):
        raise ValueError(f"optics {what}: coefficient is a number or (lo, hi, start[, vary])")
    lo, hi, start = (float(v) for v in x[:3])
    vary = bool(x[3]) if len(x) == 4 else True
    if vary and not hi > lo:
        raise ValueError(f"optics {what}: needs hi > lo, got ({lo}, {hi})")
    if vary and not lo <= start <= hi:
        raise ValueError(f"optics {what}: start {start} outside [{lo}, {hi}]")
    return [lo, hi, start, vary]


K_EDGE_ELEMENTS = ("C", "N", "O", "F")


def _norm_edges(pk, edges):
    """Multi-edge building block: optics.peaks.edges = [{"element": "C", "model"|"fit": ..., "shift", "kk_ref", "which",
    "height", "pos_flex", "fwhm_flex"}, ...] — one entry per absorption edge of the layer (each with its own peak model,
    energy shift and the composition that model was normalised to).  Top-level model/fit/shift/kk_ref/which/height/pos_flex/
    fwhm_flex are defaults for entries that omit them.  → pk with a normalised, ordered "edges" list."""
    dflt = {k: pk.pop(k) for k in ("model", "fit", "shift", "kk_ref", "which", "height", "pos_flex", "fwhm_flex") if k in pk}
    out, seen = [], set()
    for e in edges:
        e = dict(e)
        bad = set(e) - {"element", "model", "fit", "shift", "kk_ref", "which", "height", "pos_flex", "fwhm_flex"}
        if bad:
            raise ValueError(f"optics.peaks.edges entry: unknown key(s) {sorted(bad)}")
        el = str(e.get("element", ""))
        if el not in K_EDGE_ELEMENTS:
            raise ValueError(f"optics.peaks.edges: element must be one of {K_EDGE_ELEMENTS} (K edges), got '{el}'")
        if el in seen:
            raise ValueError(f"optics.peaks.edges: element {el} appears twice")
        seen.add(el)
        if "model" in e or "fit" in e:
            src = {k: e[k] for k in ("model", "fit") if k in e}
        else:
            src = {k: dflt[k] for k in ("model", "fit") if k in dflt}
        if len(src) != 1:
            raise ValueError(f"optics.peaks.edges {el}: needs exactly one of model= / fit=")
        kr = e.get("kk_ref", dflt.get("kk_ref")) or {}
        if not {"formula", "density"} <= set(kr):
            raise ValueError(f"optics.peaks.edges {el}: needs kk_ref={{'formula','density'}} (the composition its peak model "
                             f"was normalised to)")
        norm = {"element": el, **src, "shift": float(e.get("shift", dflt.get("shift", 0.0))),
                "kk_ref": {"formula": str(kr["formula"]), "density": float(kr["density"])}}
        wh = e.get("which", dflt.get("which"))
        norm["which"] = list(wh) if wh else None
        for k in ("height", "pos_flex", "fwhm_flex"):
            v = e.get(k, dflt.get(k, 0.0))
            norm[k] = {a: float(b) for a, b in v.items()} if isinstance(v, dict) else float(v)
        wf = norm["fwhm_flex"]
        if any(x >= 1.0 for x in (wf.values() if isinstance(wf, dict) else [wf])):
            raise ValueError("optics.peaks exact: fwhm_flex must be < 1 (the width stays positive)")
        out.append(norm)
    pk["edges"] = out
    return pk


def normalize_optics(o):
    """
    LayerSpec.optics → canonical dict (or None).  SLD(E) of the layer is
    Σ coef_j · T_j(E) (rsoxr_harness.optics):

      shared   True (default): every coefficient is ONE parameter for all energies
               (the model is fitted as one global objective); False: per energy
      scale    coefficient of the layer's own material table (density / amplitude
               scale); None = fixed 1 (the reference table as is)
      mix      [{"name", "material", "coef"}]  further tables (blend components)
      peaks    NEXAFS building-block deviations on top of the reference table:
               {"model" | "fit": stored peak model / nexafs fit name,
                "shift": eV added to the model's energy axis (E_model = E + shift),
                "kk": {"formula", "density"}  (tails for the KK transform),
                "which": [peak names] | None (= all),
                "height": ± fraction of each peak's height (float | {peak: frac}) → coefficient dh:<peak>,
                "pos_flex": ± eV of peak position  (float | {peak: eV})  → dmu:<peak>,
                "fwhm_flex": ± fraction of FWHM (float | {peak: frac})   → dw:<peak>,
                "reference": "table" (default: the layer's material table) | "model": the reference spectrum IS the building
                         block (peak model + edge + baseline, shifted) with the KK real part and tails from kk formula/density
                         (grid response matrix + formula offsets, escan convention: isld end nodes ∝ density) — so the
                         composition (kk formula / density) changes the optical constants and can be iterated,
                "reference": "composition": like "model", but the pre-/post-edge LEVELS come from the formula too:
                         isld = ρ·[T_pre(E) + (T(E) − T_pre(E))·S(E)] + r_C·(peaks), T = tabulated (Henke) ρ-normalised
                         absorption of the kk formula, T_pre = the same with the carbon K shell extrapolated across the edge,
                         S = the model's edge step (location/width), peaks scaled by r_C = (ρ·n_C/M)/(ρ₀·n_C0/M₀) relative to
                         "kk_ref" {"formula","density"} = the composition the peak model was normalised to (required; exact
                         peaks only).  Density and stoichiometry then move the pre-/post-edge isld and the real part;
                         use it as stage 2 after an assumed-composition (reference="model") fit,
                "composition": {"counts": {El: n | [lo, hi, start]}, "density": rho | [lo, hi, start]}  FREE density /
                         stoichiometry (reference='composition', exact=True, shared): the atom counts and the density are fit
                         coefficients ('n:<El>', 'rho'); the optical constants are evaluated on the device from cached
                         per-element tables (rsoxr_harness.free_composition); fix at least one count (only ratios matter).
                         Without this key the fixed kk formula / density route is used (unchanged),
                "exact": False (default) = first-order position / FWHM terms (coefficients dmu = height·shift, dw);
                         True = exact Gaussian peaks, nonlinear: coefficients pos:<peak> (shift, ± pos_flex eV) and
                         fw:<peak> (FWHM change, ± fwhm_flex·FWHM; fraction < 1), dh:<peak> as above — no tangent
                         approximation, any flex.  Needs the kkcalc fork (response matrix).
                "window": [lo, hi] | None, "step": fine-grid step (eV, default 0.1)}
    coefficient = number (fixed) | (lo, hi, start[, vary]).
    """
    if not o:
        return None
    o = dict(o)
    bad = set(o) - {"shared", "scale", "mix", "peaks"}
    if bad:
        raise ValueError(f"unknown optics key(s) {sorted(bad)}")
    out = {"shared": bool(o.get("shared", True)),
           "scale": _coef_spec(o.get("scale"), "scale")}
    mix = []
    for m in o.get("mix") or []:
        if not {"name", "material", "coef"} <= set(m):
            raise ValueError(f"optics mix entry {m}: need name, material, coef")
        mix.append({"name": str(m["name"]), "material": str(m["material"]),
                    "coef": _coef_spec(m["coef"], f"mix {m['name']}")})
    names = [m["name"] for m in mix]
    if len(set(names)) != len(names) or "scale" in names:
        raise ValueError(f"optics mix names must be unique and not 'scale': {names}")
    out["mix"] = mix
    pk = o.get("peaks")
    if pk:
        pk = dict(pk)
        bad = set(pk) - {"model", "fit", "shift", "kk", "which", "height", "pos_flex",
                         "fwhm_flex", "window", "step", "exact", "reference", "kk_ref", "composition", "edges"}
        if bad:
            raise ValueError(f"unknown optics.peaks key(s) {sorted(bad)}")
        edges = pk.pop("edges", None)
        if edges:
            pk = _norm_edges(pk, edges)
        elif ("model" in pk) == ("fit" in pk):
            raise ValueError("optics.peaks needs exactly one of model= / fit=")
        kk = pk.get("kk") or {}
        if not {"formula", "density"} <= set(kk):
            raise ValueError("optics.peaks needs kk={'formula': ..., 'density': ...} "
                             "(tails of the KK transform)")
        pk["kk"] = {"formula": str(kk["formula"]), "density": float(kk["density"])}
        pk["shift"] = float(pk.get("shift", 0.0))
        if pk.get("reference") not in (None, "table", "model", "composition"):
            raise ValueError("optics.peaks reference must be 'table' (the layer's material table, default), 'model' "
                             "or 'composition'")
        if pk.get("reference") in ("model", "composition"):   # only stored when set (hash stability)
            pk["reference"] = pk["reference"]
        else:
            pk.pop("reference", None)
        if pk.get("reference") == "composition":
            if not pk.get("exact"):
                raise ValueError("optics.peaks reference='composition' needs exact=True")
            if pk.get("edges"):                                  # per-edge kk_ref (checked in _norm_edges)
                pk.pop("kk_ref", None)
            else:
                kr = pk.get("kk_ref") or {}
                if not {"formula", "density"} <= set(kr):
                    raise ValueError("optics.peaks reference='composition' needs kk_ref={'formula','density'} (the composition "
                                     "the peak model was normalised to)")
                pk["kk_ref"] = {"formula": str(kr["formula"]), "density": float(kr["density"])}
        else:
            pk.pop("kk_ref", None)
            if pk.get("edges"):
                raise ValueError("optics.peaks.edges needs reference='composition' and exact=True")
        fc = pk.get("composition")
        if fc:                                                   # free density / stoichiometry (only stored when set)
            if pk.get("reference") != "composition" or not pk.get("exact") or not o.get("shared", True):
                raise ValueError("optics.peaks.composition needs reference='composition', exact=True and shared coefficients")
            if not isinstance(fc, dict) or not fc.get("counts") or "density" not in fc:
                raise ValueError("optics.peaks.composition = {'counts': {El: n | [lo, hi, start]}, 'density': rho | [lo, hi, start]}")

            def _spec(v, what):
                if isinstance(v, (list, tuple)):
                    if len(v) != 3 or not (float(v[0]) < float(v[1])) or not (float(v[0]) <= float(v[2]) <= float(v[1])):
                        raise ValueError(f"composition {what}: [lo, hi, start] with lo < hi and start inside, got {list(v)}")
                    return [float(t) for t in v]
                return float(v)
            counts = {str(k): _spec(v, f"count {k}") for k, v in fc["counts"].items()}
            if all(isinstance(v, list) for v in counts.values()):
                raise ValueError("optics.peaks.composition: fix at least one atom count (only the ratios n_i/n_j and the density "
                                 "matter; scaling all counts is degenerate)")
            pk["composition"] = {"counts": counts, "density": _spec(fc["density"], "density")}
        else:
            pk.pop("composition", None)
        if pk.get("exact"):                       # only stored when set: recipes without it keep their physics hash
            pk["exact"] = True
        else:
            pk.pop("exact", None)
        pk["step"] = float(pk.get("step", 0.1))
        pk["which"] = list(pk["which"]) if pk.get("which") else None
        for k in ("height", "pos_flex", "fwhm_flex"):
            v = pk.get(k, 0.0)
            pk[k] = {a: float(b) for a, b in v.items()} if isinstance(v, dict) else float(v)
        if pk.get("window"):
            pk["window"] = [float(pk["window"][0]), float(pk["window"][1])]
        else:
            pk["window"] = None
        if pk.get("exact"):
            wf = pk["fwhm_flex"]
            if any(v >= 1.0 for v in (wf.values() if isinstance(wf, dict) else [wf])):
                raise ValueError("optics.peaks exact: fwhm_flex must be < 1 (the width stays positive)")
        out["peaks"] = pk
    else:
        out["peaks"] = None
    return out


@dataclass
class LayerSpec:
    """
    One slab.  material=None means an energy-independent constant SLD
    (constant_sld, default 0 + 0j – i.e. air).

    sld_offset       : bounds relative to the tabulated SLD at each energy
    sld_real_bounds /
    sld_imag_bounds  : absolute bounds; override sld_offset when given
    Unbounded SLDs are fixed at the tabulated value.
    """
    name: str
    material: str | None = None
    thickness: float = 0.0
    roughness: float = 0.0
    thickness_bounds: tuple | None = None
    roughness_bounds: tuple | None = None
    sld_offset: dict | None = None
    sld_real_bounds: tuple | None = None
    sld_imag_bounds: tuple | None = None
    constant_sld: dict | None = None
    optics: dict | None = None      # linear-combination optical constants (normalize_optics)

    def __post_init__(self):
        self.thickness = float(self.thickness)
        self.roughness = float(self.roughness)
        for f in _BOUND_FIELDS:
            setattr(self, f, _bound(getattr(self, f)))
        self.sld_offset = _offset(self.sld_offset)
        self.optics = normalize_optics(self.optics)
        if self.material is None and self.constant_sld is None:
            self.constant_sld = {"real": 0.0, "imag": 0.0}

    @property
    def is_constant(self):
        return self.material is None

    def to_json(self):
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_json(cls, d):
        return cls(**d)

    def layer_params(self):
        """Entry for generate_batch_models' base_layer_params."""
        p = {"thickness": self.thickness, "roughness": self.roughness}
        for f in _BOUND_FIELDS:
            v = getattr(self, f)
            if v is not None:
                p[f] = v
        if self.is_constant:
            p.setdefault("thickness_bounds", (self.thickness, self.thickness, False))
            p.setdefault("roughness_bounds", (self.roughness, self.roughness, False))
            p.setdefault("sld_real_bounds", (self.constant_sld["real"],) * 2 + (False,))
            p.setdefault("sld_imag_bounds", (self.constant_sld["imag"],) * 2 + (False,))
        return p


@dataclass
class InstrumentSpec:
    """scale_bounds / bkg_bounds are multiplicative factors (Model_Setup
    convention); dq_bounds are absolute.  bkg=None → data minimum."""
    scale: float = 1.0
    scale_bounds: tuple = (0.1, 10.0)
    vary_scale: bool = True
    bkg: float | None = None
    bkg_bounds: tuple = (0.01, 10.0)
    vary_bkg: bool = True
    dq: float = 1.6
    dq_bounds: tuple = (1.0, 2.0)
    vary_dq: bool = False

    def __post_init__(self):
        for f in ("scale_bounds", "bkg_bounds", "dq_bounds"):
            setattr(self, f, tuple(float(x) for x in getattr(self, f)))

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        return cls(**d)

    def generate_kwargs(self):
        return asdict(self)


def optics_coefficients(o, layer):
    """Names of the coefficients of an optics spec that can vary (scale, mix, and the
    peak dh / dmu / dw terms, whose bounds are resolved from the peak model at build time)."""
    names = []
    if isinstance(o["scale"], list) and o["scale"][3]:
        names.append(f"{layer} - c:scale")
    names += [f"{layer} - c:{m['name']}" for m in o["mix"]
              if isinstance(m["coef"], list) and m["coef"][3]]
    pk = o.get("peaks")
    if pk and (pk["height"] or pk["pos_flex"] or pk["fwhm_flex"] or pk.get("composition")
               or any(e[k] for e in pk.get("edges") or [] for k in ("height", "pos_flex", "fwhm_flex"))):
        names.append(f"{layer} - peaks")        # placeholder: resolved to dh/dmu/dw per peak
    return names


@dataclass
class ModelRecipe:
    name: str
    layers: list
    instrument: InstrumentSpec = field(default_factory=InstrumentSpec)
    parent: str | None = None
    ops: list = field(default_factory=list)
    description: str = ""
    overrides: list = field(default_factory=list)
    seed: dict | None = None      # {"model", "criteria", "runs": {E: run}}
    links: dict | None = None     # {"params": {layer: [thickness|roughness]},
                                  #  "energies": [E, ...] | None (= all data)}
    group_settings: dict | None = None   # {group: {"instrument": {field: value}, "layers": {layer: {field: value}}}} — per
                                         # link group (links.groups) overrides of the instrument / layer start values and bounds

    def __post_init__(self):
        self.layers = [l if isinstance(l, LayerSpec) else LayerSpec.from_json(l)
                       for l in self.layers]
        if isinstance(self.instrument, dict):
            self.instrument = InstrumentSpec.from_json(self.instrument)
        self.overrides = sorted((_norm_override(o) for o in self.overrides),
                                key=lambda o: (o["energy"], o["layer"]))
        self.links = _norm_links(self.links)
        self.group_settings = _norm_group_settings(self.group_settings)

    @property
    def has_shared_optics(self):
        """True if a layer's optical-constant coefficients are shared across energies."""
        return any(l.optics and l.optics["shared"] and optics_coefficients(l.optics, l.name)
                   for l in self.layers)

    @property
    def is_linked(self):
        """True if some parameter is shared across energies (global fit)."""
        return bool(self.links and self.links["params"]) or self.has_shared_optics

    def overrides_at(self, energy):
        return [o for o in self.overrides if abs(o["energy"] - float(energy)) < 1e-3]

    # --- access ---------------------------------------------------------
    @property
    def layer_order(self):
        return [l.name for l in self.layers]

    def layer(self, name):
        for l in self.layers:
            if l.name == name:
                return l
        raise KeyError(f"{self.name} has no layer '{name}' "
                       f"(layers: {self.layer_order})")

    def index(self, name):
        return self.layer_order.index(self.layer(name).name)

    def materials_used(self):
        used = {l.material for l in self.layers if l.material}
        for l in self.layers:
            if l.optics:
                used |= {m["material"] for m in l.optics["mix"]}
        return sorted(used)

    # --- serialisation ----------------------------------------------------
    def to_json(self):
        return {
            "name": self.name,
            "parent": self.parent,
            "description": self.description,
            "ops": copy.deepcopy(self.ops),
            "layers": [l.to_json() for l in self.layers],
            "instrument": self.instrument.to_json(),
            **({"overrides": copy.deepcopy(self.overrides)} if self.overrides else {}),
            **({"seed": copy.deepcopy(self.seed)} if self.seed else {}),
            **({"links": copy.deepcopy(self.links)} if self.links else {}),
            **({"group_settings": copy.deepcopy(self.group_settings)} if self.group_settings else {}),
        }

    @classmethod
    def from_json(cls, d):
        return cls(name=d["name"], layers=d["layers"],
                   instrument=d.get("instrument", {}),
                   parent=d.get("parent"), ops=d.get("ops", []),
                   description=d.get("description", ""),
                   overrides=d.get("overrides", []), seed=d.get("seed"),
                   links=d.get("links"), group_settings=d.get("group_settings"))

    def physics_hash(self):
        """Hash of what determines the objectives (layers + instrument)."""
        d = {"layers": [l.to_json() for l in self.layers],
             "instrument": self.instrument.to_json()}
        if self.overrides:          # absent → hash unchanged for older recipes
            d["overrides"] = self.overrides
        if self.seed:
            d["seed"] = {"model": self.seed["model"], "runs": self.seed.get("runs")}
            for k in ("layers", "instrument"):     # absent → older hashes unchanged
                if k in self.seed:
                    d["seed"][k] = self.seed[k]
        if self.links:
            d["links"] = self.links
        if self.group_settings:
            d["group_settings"] = self.group_settings
        payload = json.dumps(d, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # --- bridge to batch.generate_batch_models ----------------------------
    def to_generate_kwargs(self, material_arrays):
        """
        material_arrays : {material_name: ndarray [E, Re, Im]}

        Returns kwargs for batch.generate_batch_models (minus data_dict,
        energy_list, sample_name).  SLD arrays are keyed by *layer* name so
        several layers can share one material.
        """
        sld_arrays, constants, lp, offsets = {}, {}, {}, {}
        for l in self.layers:
            if l.is_constant:
                constants[l.name] = dict(l.constant_sld)
            else:
                if l.material not in material_arrays:
                    raise KeyError(f"Layer '{l.name}' uses material "
                                   f"'{l.material}', which is not registered.")
                sld_arrays[l.name] = material_arrays[l.material][:, :3]
            lp[l.name] = l.layer_params()
            if l.sld_offset:
                offsets[l.name] = dict(l.sld_offset)
        kw = dict(material_sld_arrays=sld_arrays, constant_materials=constants,
                  base_layer_params=lp, layer_order=self.layer_order,
                  sld_offset_bounds=offsets)
        kw.update(self.instrument.generate_kwargs())
        return kw


# ---------------------------------------------------------------------------
# Derivation ops  (each returns a NEW recipe; the input is never mutated)
# ---------------------------------------------------------------------------

_LAYER_FIELDS = {f.name for f in fields(LayerSpec)} - {"name"}
_INSTR_FIELDS = {f.name for f in fields(InstrumentSpec)}


def _check_layer_fields(kw):
    bad = set(kw) - _LAYER_FIELDS
    if bad:
        raise ValueError(f"Unknown layer field(s) {sorted(bad)}; "
                         f"allowed: {sorted(_LAYER_FIELDS)}")


def add_layer(r, name, above=None, below=None, like=None, **kw):
    """
    Insert a new layer directly above or below an existing one.
    like=<layer> copies that layer's settings first; kw then override.
    material defaults to like's material, else to `name`.
    """
    if (above is None) == (below is None):
        raise ValueError("add_layer needs exactly one of above= / below=")
    if name in r.layer_order:
        raise ValueError(f"Layer '{name}' already exists in {r.name}")
    _check_layer_fields(kw)
    base = r.layer(like).to_json() if like else {}
    base.pop("name", None)
    base.update(kw)
    base.setdefault("material", name)
    new = LayerSpec(name=name, **base)
    out = copy.deepcopy(r)
    i = out.index(above) if above else out.index(below) + 1
    out.layers.insert(i, new)
    return out


def remove_layer(r, name):
    out = copy.deepcopy(r)
    out.layers.pop(out.index(name))
    out.overrides = [o for o in out.overrides if o["layer"] != name]
    if out.group_settings:
        gs = copy.deepcopy(out.group_settings)
        for v in gs.values():
            (v.get("layers") or {}).pop(name, None)
        out.group_settings = _norm_group_settings(gs)
    if out.links:
        out.links["params"].pop(name, None)
        out.links = _norm_links(out.links)
    return out


def move_layer(r, name, above=None, below=None):
    if (above is None) == (below is None):
        raise ValueError("move_layer needs exactly one of above= / below=")
    out = copy.deepcopy(r)
    lay = out.layers.pop(out.index(name))
    i = out.index(above) if above else out.index(below) + 1
    out.layers.insert(i, lay)
    return out


def set_layer(r, layer, **kw):
    """Change values / bounds / offsets of one layer (None clears a bound)."""
    _check_layer_fields(kw)
    out = copy.deepcopy(r)
    l = out.layer(layer)
    d = l.to_json()
    d.update(kw)
    out.layers[out.index(layer)] = LayerSpec.from_json(
        {k: v for k, v in d.items() if v is not None})
    return out


def set_material(r, layer, material):
    return set_layer(r, layer, material=material)


def rename_layer(r, old, new):
    if new in r.layer_order:
        raise ValueError(f"Layer '{new}' already exists")
    out = copy.deepcopy(r)
    out.layer(old).name = new
    for o in out.overrides:
        if o["layer"] == old:
            o["layer"] = new
    if out.links and old in out.links["params"]:
        out.links["params"][new] = out.links["params"].pop(old)
    return out


def set_instrument(r, **kw):
    bad = set(kw) - _INSTR_FIELDS
    if bad:
        raise ValueError(f"Unknown instrument field(s) {sorted(bad)}")
    out = copy.deepcopy(r)
    d = out.instrument.to_json()
    d.update(kw)
    out.instrument = InstrumentSpec.from_json(d)
    return out


# --- energy links (global fits) ---------------------------------------------

LINKABLE = ("thickness", "roughness")


def _norm_links(d):
    """{"params": {layer: [...]}, "energies": None | [E | {"erange": [lo, hi]}]}.
    An erange entry is resolved to data energies by the project on save."""
    if not d:
        return None
    params = {}
    for layer, ps in (d.get("params") or {}).items():
        ps = [ps] if isinstance(ps, str) else list(ps)
        bad = set(ps) - set(LINKABLE)
        if bad:
            raise ValueError(f"cannot link {sorted(bad)} of '{layer}'; "
                             f"linkable: {list(LINKABLE)}")
        ps = [p for p in LINKABLE if p in ps]
        if ps:
            params[str(layer)] = ps
    en = _norm_energy_entries(d.get("energies"))
    groups = d.get("groups")
    if groups:
        groups = {str(g): _norm_energy_entries(v) for g, v in groups.items()}
        if any(not v for v in groups.values()):
            raise ValueError("link groups: every group needs at least one energy")
    else:
        groups = None
    if not params and en is None:
        return None
    out = {"params": params, "energies": en}
    if groups:                                 # only stored when set: recipes without groups keep their physics hash
        out["groups"] = groups
    return out


def _norm_energy_entries(en):
    if en is None:
        return None
    fl = sorted({float(e) for e in en if not isinstance(e, dict)})
    rg = [{"erange": sorted(float(x) for x in e["erange"])} for e in en if isinstance(e, dict)]
    return fl + rg


def link(r, layer, params=LINKABLE):
    """
    Share `layer`'s thickness and/or roughness across all fitted energies
    (one parameter for the whole global fit).  SLD, scale and bkg stay per
    energy.  A recipe with links is fitted as one global objective over its
    link energy set (see link_energies).
    """
    r.layer(layer)
    out = copy.deepcopy(r)
    cur = copy.deepcopy(out.links) or {"params": {}, "energies": None}
    ps = [params] if isinstance(params, str) else list(params)
    cur["params"][layer] = sorted(set(cur["params"].get(layer, [])) | set(ps),
                                  key=LINKABLE.index)
    out.links = _norm_links(cur)
    return out


def unlink(r, layer=None, params=None):
    """Remove links (all, one layer's, or some of its params)."""
    out = copy.deepcopy(r)
    if not out.links:
        return out
    cur = out.links
    for l in ([layer] if layer else list(cur["params"])):
        if l not in cur["params"]:
            continue
        keep = [] if params is None else [p for p in cur["params"][l]
                                          if p not in ([params] if isinstance(params, str) else params)]
        if keep:
            cur["params"][l] = keep
        else:
            del cur["params"][l]
    out.links = _norm_links(cur)
    return out


def link_energies(r, energies=None, erange=None):
    """
    Fix the energy set of the global fit: energies=[...] and/or
    erange=(lo, hi) (matched to data energies by the project).  Both None →
    all data energies.  The set is part of the model so global χ² / log Z are
    comparable between runs of the same model.
    """
    out = copy.deepcopy(r)
    cur = copy.deepcopy(out.links) or {"params": {}, "energies": None}
    if energies is None and erange is None:
        cur["energies"] = None
    else:
        es = list(energies or [])
        if erange is not None:
            es.append({"erange": [float(x) for x in erange]})
        cur["energies"] = es
    out.links = _norm_links(cur)
    return out


def link_groups(r, groups=None):
    """
    Share the linked thickness / roughness only WITHIN groups of energies instead of across all of them: one parameter per
    group (e.g. {"C": [{"erange": [270, 350]}], "O": [{"erange": [520, 560]}]} when the carbon- and oxygen-edge angle scans
    sit at slightly different film thicknesses).  Optics coefficients (peaks, density, composition) stay shared by every
    energy.  groups=None removes the grouping.  Needs links (see link) and covers all link energies, each in one group.
    """
    out = copy.deepcopy(r)
    cur = copy.deepcopy(out.links) or {"params": {}, "energies": None}
    if groups:
        cur["groups"] = {str(g): list(v) for g, v in groups.items()}
    else:
        cur.pop("groups", None)
    out.links = _norm_links(cur)
    return out


def _norm_group_settings(d):
    """{group: {"instrument": {...}, "layers": {layer: {...}}}} with the fields checked; empty groups dropped."""
    if not d:
        return None
    out = {}
    for g, v in d.items():
        v = dict(v)
        bad = set(v) - {"instrument", "layers"}
        if bad:
            raise ValueError(f"group_settings '{g}': unknown key(s) {sorted(bad)} (instrument, layers)")
        ins = dict(v.get("instrument") or {})
        badi = set(ins) - _INSTR_FIELDS
        if badi:
            raise ValueError(f"group_settings '{g}': unknown instrument field(s) {sorted(badi)}")
        lay = {}
        for l, kw in (v.get("layers") or {}).items():
            kw = dict(kw)
            _check_layer_fields(kw)
            if kw:
                lay[str(l)] = kw
        ent = {}
        if ins:
            ent["instrument"] = ins
        if lay:
            ent["layers"] = lay
        if ent:
            out[str(g)] = ent
    return out or None


def group_settings(r, group, instrument=None, layers=None):
    """
    For the energies of link group `group` (see link_groups) use other instrument settings (dq, scale / bkg start and bounds, ...)
    and/or other layer start values and bounds (thickness, thickness_bounds, roughness_bounds, sld_offset, ...) than the model's
    — e.g. carbon- and oxygen-edge data of one sample taken with different resolution and with different thickness ranges.
    Merges with earlier settings of the group.  instrument={field: value}, layers={layer: {field: value}}.
    """
    out = copy.deepcopy(r)
    cur = copy.deepcopy(out.group_settings) or {}
    ent = cur.setdefault(str(group), {})
    if instrument:
        ent.setdefault("instrument", {}).update(instrument)
    for l, kw in (layers or {}).items():
        r.layer(l)
        ent.setdefault("layers", {}).setdefault(l, {}).update(kw)
    out.group_settings = _norm_group_settings(cur)
    return out


def effective_recipe(r, group=None):
    """The recipe as built for the energies of link group `group`: the model with that group's instrument / layer settings applied."""
    gs = (r.group_settings or {}).get(group) if group is not None else None
    if not gs:
        return r
    out = copy.deepcopy(r)
    if gs.get("instrument"):
        out = set_instrument(out, **gs["instrument"])
    for l, kw in (gs.get("layers") or {}).items():
        out = set_layer(out, l, **kw)
    out.group_settings = None
    return out


# --- per-energy overrides ----------------------------------------------------

_OVR_FIELDS = ("sld_real", "sld_imag", "sld_offset", "thickness", "roughness")


def _norm_override(o):
    o = dict(o)
    bad = set(o) - set(_OVR_FIELDS) - {"energy", "layer"}
    if bad:
        raise ValueError(f"unknown override field(s) {sorted(bad)}; "
                         f"allowed: {list(_OVR_FIELDS)}")
    out = {"energy": float(o["energy"]), "layer": str(o["layer"])}
    for k in ("sld_real", "sld_imag", "thickness", "roughness"):
        if o.get(k) is not None:
            out[k] = float(o[k])
    if o.get("sld_offset") is not None:
        out["sld_offset"] = _offset(o["sld_offset"])
    if len(out) == 2:
        raise ValueError("an override needs at least one of " + ", ".join(_OVR_FIELDS))
    return out


def set_energy_override(r, layer, energies=None, energy=None, **kw):
    """
    At the given energy/energies only, start `layer` from other values.
    sld_real / sld_imag: new initial SLD; bounds are re-centred on it using
    sld_offset (default: the layer's own sld_offset).  sld_offset alone (no
    sld_real/sld_imag for that part) re-windows the bounds around the
    tabulated SLD and keeps the current start value.  thickness / roughness:
    new initial values within the layer's usual bounds.  Merges with an
    existing override for the same energy and layer.
    """
    r.layer(layer)                                        # must exist
    es = [energy] if energy is not None else list(energies or [])
    if not es:
        raise ValueError("set_energy_override needs energy= or energies=")
    out = copy.deepcopy(r)
    for e in es:
        new = _norm_override({"energy": e, "layer": layer, **kw})
        cur = [o for o in out.overrides
               if o["layer"] == layer and abs(o["energy"] - new["energy"]) < 1e-3]
        if cur:
            cur[0].update({k: v for k, v in new.items() if k not in ("energy", "layer")})
        else:
            out.overrides.append(new)
    out.overrides.sort(key=lambda o: (o["energy"], o["layer"]))
    return out


def clear_energy_override(r, layer=None, energies=None, energy=None):
    """Remove overrides (all, one layer's, and/or at given energies)."""
    es = [energy] if energy is not None else energies
    out = copy.deepcopy(r)
    out.overrides = [o for o in out.overrides
                     if not ((layer is None or o["layer"] == layer)
                             and (es is None or any(abs(o["energy"] - float(e)) < 1e-3
                                                    for e in es)))]
    return out


def seed_from_fit(r, model, criteria="best", layers=None, instrument=True):
    """
    Start this recipe's *varying* parameters from `model`'s fitted values
    (per energy, matched by exact parameter name).  The project resolves which
    run is used at each energy when the recipe is saved and records it, so the
    start point is reproducible.  Bounds are unchanged; out-of-bounds seeds
    are clipped.  model=None removes the seed.

    layers=[...] seeds only those layers' parameters ("<layer> - ..."); the
    instrument parameters (scale, bkg, ...) follow `instrument`.  Other layers
    start from the recipe values.
    """
    out = copy.deepcopy(r)
    if model is None:
        out.seed = None
        return out
    out.seed = {"model": str(model), "criteria": criteria}
    if layers is not None:
        for l in layers:
            r.layer(l)                                     # must exist
        out.seed["layers"] = [str(l) for l in layers]
        out.seed["instrument"] = bool(instrument)
    elif not instrument:
        out.seed["instrument"] = False
    return out


def seed_selects(seed, pname):
    """True if a seed spec covers parameter `pname`."""
    if " - " not in pname:                                # scale, bkg, dq ...
        return seed.get("instrument", True)
    layers = seed.get("layers")
    return layers is None or pname.split(" - ", 1)[0] in layers


def apply_seed(values, objective, seed=None):
    """
    values: {param_name: fitted value} for one energy.  Sets varying
    parameters of `objective` (clipped into bounds) → (n_seeded, clipped list).
    seed (the recipe's seed spec) restricts which parameters are set.
    """
    n, clipped = 0, []
    for p in objective.parameters.flattened():
        if not p.vary or p.name not in values:
            continue
        if seed is not None and not seed_selects(seed, p.name):
            continue
        v = float(values[p.name])
        lo, hi = getattr(p.bounds, "lb", -np.inf), getattr(p.bounds, "ub", np.inf)
        if v < lo or v > hi:
            clipped.append((p.name, v, float(lo), float(hi)))
            v = float(min(max(v, lo), hi))
        p.value = v
        n += 1
    return n, clipped


def apply_overrides(r, energy, objective, rebound=True):
    """
    Apply r's overrides at `energy` to a built objective (in place).
    rebound=False skips bounds-only SLD re-windowing, which must run exactly
    once (it reads the tabulated centre back from the current bounds).
    """
    params = {p.name: p for p in objective.parameters.flattened()}
    done = []
    for o in r.overrides_at(energy):
        lay = r.layer(o["layer"])
        off = o.get("sld_offset") or lay.sld_offset or {}
        for part, key, pname in (("real", "sld_real", f"{lay.name} - sld"),
                                 ("imag", "sld_imag", f"{lay.name} - isld")):
            if key not in o:
                if (rebound and part in (o.get("sld_offset") or {})
                        and part in (lay.sld_offset or {})):
                    # bounds-only: re-window around the tabulated SLD, keep the
                    # current (possibly seeded) start value
                    p = params[pname]
                    lo, hi, vary = o["sld_offset"][part]
                    centre = float(p.bounds.ub) - lay.sld_offset[part][1]
                    lo, hi = centre + lo, centre + hi
                    if part == "imag":
                        lo = max(0.0, lo)
                    v = float(min(max(p.value, lo), hi))
                    p.setp(value=v, bounds=(lo, hi), vary=vary)
                    done.append(f"{pname} bounds=[{lo:g}, {hi:g}]")
                continue
            p = params[pname]
            v = o[key]
            if part in off:
                lo, hi, vary = off[part]
                lo, hi = v + lo, v + hi
                if part == "imag":
                    lo = max(0.0, lo)
                    v = max(0.0, v)
                p.setp(value=v, bounds=(lo, hi), vary=vary)
            elif getattr(lay, f"sld_{part}_bounds") is not None:   # absolute bounds
                p.value = v
            else:                                           # fixed SLD
                p.setp(value=v, vary=False)
            done.append(f"{pname}={v:g}")
        for key, pname in (("thickness", f"{lay.name} - thick"),
                           ("roughness", f"{lay.name} - rough")):
            if key in o:
                params[pname].value = o[key]
                done.append(f"{pname}={o[key]:g}")
    return done


OPS = {
    "add_layer": add_layer,
    "remove_layer": remove_layer,
    "move_layer": move_layer,
    "set_layer": set_layer,
    "set_bounds": set_layer,       # alias
    "set_material": set_material,
    "rename_layer": rename_layer,
    "set_instrument": set_instrument,
    "set_energy_override": set_energy_override,
    "clear_energy_override": clear_energy_override,
    "seed_from_fit": seed_from_fit,
    "link": link,
    "unlink": unlink,
    "link_energies": link_energies,
    "link_groups": link_groups,
    "group_settings": group_settings,
}


def apply_op(r, op):
    op = dict(op)
    kind = op.pop("op")
    if kind not in OPS:
        raise ValueError(f"Unknown op '{kind}'; known: {sorted(OPS)}")
    return OPS[kind](r, **op)


def derive(parent, new_name, ops, description=""):
    """Apply ops (list of {'op': ..., ...}) to parent → new recipe with lineage."""
    out = copy.deepcopy(parent)
    for op in ops:
        out = apply_op(out, op)
    out.name = new_name
    out.parent = parent.name
    out.ops = copy.deepcopy(list(ops))
    out.description = description
    return out


# ---------------------------------------------------------------------------
# Validation, diff, display
# ---------------------------------------------------------------------------

def validate(r, known_materials=None):
    """Return (errors, warnings) lists of strings."""
    errors, warnings = [], []
    names = r.layer_order
    if len(set(names)) != len(names):
        errors.append(f"duplicate layer names: {names}")
    if not r.layers:
        errors.append("recipe has no layers")
        return errors, warnings
    if not r.layers[0].is_constant:
        warnings.append(f"top layer '{names[0]}' is not a constant (air) layer")
    if known_materials is not None:
        for l in r.layers:
            if l.material and l.material not in known_materials:
                errors.append(f"layer '{l.name}': material '{l.material}' "
                              f"is not registered")
    for l in r.layers:
        for f, val in (("thickness_bounds", l.thickness),
                       ("roughness_bounds", l.roughness)):
            b = getattr(l, f)
            if b is None:
                continue
            lo, hi, vary = b
            if vary and not hi > lo:
                errors.append(f"layer '{l.name}' {f}={b}: vary=True needs hi > lo")
            elif vary and not lo <= val <= hi:
                errors.append(f"layer '{l.name}': initial "
                              f"{f.split('_')[0]}={val} outside {f}={b}")
        for part, b in (l.sld_offset or {}).items():
            lo, hi, vary = b
            if vary and not hi > lo:
                errors.append(f"layer '{l.name}' sld_offset[{part}]={b}: "
                              f"vary=True needs hi > lo")
            elif vary and not lo <= 0 <= hi:
                warnings.append(f"layer '{l.name}' sld_offset[{part}]={b} "
                                f"excludes the tabulated SLD")
        if (not l.is_constant and l.sld_offset is None
                and l.sld_real_bounds is None and l.sld_imag_bounds is None):
            pass
    for l in r.layers:
        if not l.optics:
            continue
        if l.is_constant or not l.material:
            errors.append(f"layer '{l.name}': optics needs a material (the reference table)")
        if l.sld_offset or l.sld_real_bounds or l.sld_imag_bounds:
            errors.append(f"layer '{l.name}': optics replaces the per-energy SLD window; "
                          f"clear sld_offset / sld_*_bounds")
        if known_materials is not None:
            for m in l.optics["mix"]:
                if m["material"] not in known_materials:
                    errors.append(f"layer '{l.name}': mix material '{m['material']}' "
                                  f"is not registered")
        if not any(isinstance(c, list) and c[3] for c in
                   [l.optics["scale"]] + [m["coef"] for m in l.optics["mix"]]) \
                and not (l.optics["peaks"] and (l.optics["peaks"]["height"]
                                                or l.optics["peaks"]["pos_flex"]
                                                or l.optics["peaks"]["fwhm_flex"]
                                                or l.optics["peaks"].get("composition")
                                                or any(e[k] for e in l.optics["peaks"].get("edges") or []
                                                       for k in ("height", "pos_flex", "fwhm_flex")))):
            warnings.append(f"layer '{l.name}': optics has no free coefficient "
                            f"(the layer is just its reference table)")
    for o in r.overrides:
        if o["layer"] in names and r.layer(o["layer"]).optics and (
                "sld_real" in o or "sld_imag" in o or "sld_offset" in o):
            errors.append(f"override at {o['energy']:g} eV sets the SLD of optics layer "
                          f"'{o['layer']}'")
    for o in r.overrides:
        if o["layer"] not in names:
            errors.append(f"override at {o['energy']:g} eV names missing layer "
                          f"'{o['layer']}'")
            continue
        l = r.layer(o["layer"])
        for key, b in (("thickness", l.thickness_bounds), ("roughness", l.roughness_bounds)):
            if key in o and b is not None and b[2] and not b[0] <= o[key] <= b[1]:
                errors.append(f"override {o['layer']} {key}={o[key]:g} at "
                              f"{o['energy']:g} eV outside {b[:2]}")
        if l.is_constant and ("sld_real" in o or "sld_imag" in o):
            errors.append(f"override changes the SLD of constant layer '{l.name}'")
        bounds_only = [k for k in (o.get("sld_offset") or {})
                       if f"sld_{k}" not in o and k not in (l.sld_offset or {})]
        if bounds_only:
            errors.append(f"override at {o['energy']:g} eV re-bounds {o['layer']} "
                          f"{bounds_only} but the layer has no sld_offset for it")
    if r.links:
        for layer, ps in r.links["params"].items():
            if layer not in names:
                errors.append(f"link names missing layer '{layer}'")
                continue
            l = r.layer(layer)
            for pn in ps:
                b = getattr(l, f"{pn}_bounds")
                if l.is_constant or b is None or not b[2]:
                    warnings.append(f"link {layer} {pn}: parameter is fixed, "
                                    f"linking has no effect")
                if any(o["layer"] == layer and pn in o for o in r.overrides):
                    errors.append(f"link {layer} {pn}: a per-energy override sets "
                                  f"its start value; clear it or unlink")
        if r.links["params"] and r.links.get("energies") is not None \
                and len(r.links["energies"]) < 2:
            errors.append("a global fit needs at least 2 link energies")
    for g, v in (r.group_settings or {}).items():
        if not (r.links and g in (r.links.get("groups") or {})):
            errors.append(f"group_settings names group '{g}', which is not a link group (link_groups op)")
        for l in (v.get("layers") or {}):
            if l not in names:
                errors.append(f"group_settings '{g}' names missing layer '{l}'")
    return errors, warnings


def _fmt_b(b):
    if b is None:
        return "fixed"
    lo, hi, vary = b
    return f"[{lo:g}, {hi:g}]" + ("" if vary else " (fixed)")


def _fmt_off(o):
    if not o:
        return "fixed"
    parts = []
    for k in ("real", "imag"):
        if k in o:
            lo, hi, vary = o[k]
            s = f"±{hi:g}" if lo == -hi else f"[{lo:+g}, {hi:+g}]"
            parts.append(f"{k[:2]} {s}" + ("" if vary else " (fixed)"))
    return ", ".join(parts)


def layer_table(r):
    """Plain-text table of a recipe's layers (top → bottom)."""
    rows = [("layer", "material", "thick", "thick bounds", "rough",
             "rough bounds", "SLD")]
    for l in r.layers:
        if l.is_constant:
            sld = f"const {l.constant_sld['real']:g}+{l.constant_sld['imag']:g}j"
        elif l.optics:
            sld = "optics (see below)"
        elif l.sld_real_bounds or l.sld_imag_bounds:
            sld = f"abs re {_fmt_b(l.sld_real_bounds)}, im {_fmt_b(l.sld_imag_bounds)}"
        else:
            sld = _fmt_off(l.sld_offset)
        rows.append((l.name, l.material or "-", f"{l.thickness:g}",
                     _fmt_b(l.thickness_bounds), f"{l.roughness:g}",
                     _fmt_b(l.roughness_bounds), sld))
    w = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in rows]
    lines.insert(1, "  ".join("-" * x for x in w))
    ins = r.instrument
    lines.append(
        f"instrument: scale={ins.scale:g} x{list(ins.scale_bounds)} "
        f"{'vary' if ins.vary_scale else 'fixed'} | bkg="
        f"{'auto' if ins.bkg is None else f'{ins.bkg:g}'} x{list(ins.bkg_bounds)} "
        f"{'vary' if ins.vary_bkg else 'fixed'} | dq={ins.dq:g} "
        f"{list(ins.dq_bounds) if ins.vary_dq else '(fixed)'}")
    for l in r.layers:
        if l.optics:
            lines.append(f"optics {l.name}: " + _fmt_optics(l))
    for o in r.overrides:
        lines.append("override " + _fmt_override(o, r))
    if r.seed:
        lines.append("seed " + _fmt_seed(r.seed))
    if r.links:
        lines.append("links " + _fmt_links(r.links))
    for g, v in (r.group_settings or {}).items():
        bits = []
        if v.get("instrument"):
            bits.append("instrument " + ", ".join(f"{k}={x}" for k, x in v["instrument"].items()))
        for l, kw in (v.get("layers") or {}).items():
            bits.append(f"{l}: " + ", ".join(f"{k}={x}" for k, x in kw.items()))
        lines.append(f"group '{g}' settings: " + "; ".join(bits))
    return "\n".join(lines)


def _fmt_coef(c):
    if c is None:
        return "fixed 1"
    if isinstance(c, float):
        return f"fixed {c:g}"
    return f"[{c[0]:g}, {c[1]:g}] start {c[2]:g}" + ("" if c[3] else " fixed")


def _fmt_optics(l):
    o = l.optics
    parts = [f"{l.material} x scale {_fmt_coef(o['scale'])}"]
    for m in o["mix"]:
        parts.append(f"+ {m['material']} x {m['name']} {_fmt_coef(m['coef'])}")
    pk = o.get("peaks")
    if pk:
        if pk.get("edges"):
            src = " + ".join(f"{e['element']}-edge {e.get('model') or 'fit ' + e['fit']}" for e in pk["edges"])
            fl = ", ".join(f"{e['element']}: " + "/".join(f"{k}={e[k]}" for k in ("height", "pos_flex", "fwhm_flex") if e[k])
                           for e in pk["edges"] if any(e[k] for k in ("height", "pos_flex", "fwhm_flex")))
        else:
            src = pk.get("model") or f"fit {pk['fit']}"
            fl = ", ".join(f"{k}={pk[k]}" for k in ("height", "pos_flex", "fwhm_flex") if pk[k])
        parts.append(f"+ building block {src} ({pk['kk']['formula']} @ {pk['kk']['density']:g}; "
                     f"{fl or 'no free terms'}"
                     + (f"; shift {pk['shift']:+g} eV" if pk["shift"] else "")
                     + ("; exact nonlinear peaks" if pk.get("exact") else "")
                     + ("; reference = building block itself" if pk.get("reference") == "model" else "")
                     + ("; reference = building block with composition-derived levels" if pk.get("reference") == "composition" else "")
                     + ("; FREE composition " + ", ".join(f"{k}={v}" for k, v in pk["composition"]["counts"].items())
                        + f", rho={pk['composition']['density']}" if pk.get("composition") else "") + ")")
    parts.append("coefficients " + ("shared across energies (global fit)" if o["shared"]
                                    else "per energy"))
    return "; ".join(parts)


def _fmt_links(lk):
    ps = "; ".join(f"{l} {'+'.join(v)}" for l, v in lk["params"].items()) or "(none)"
    en = lk.get("energies")
    en = ("all data energies" if en is None else
          f"{len(en)} energies " + ", ".join(f"{e:g}" if not isinstance(e, dict)
                                             else f"{e['erange'][0]:g}–{e['erange'][1]:g}"
                                             for e in en))
    gr = lk.get("groups")
    if gr:
        gs = "; ".join(f"{g}: " + ", ".join(f"{e:g}" if not isinstance(e, dict) else f"{e['erange'][0]:g}–{e['erange'][1]:g}"
                                            for e in v) for g, v in gr.items())
        ps += f" (one per group: {gs})"
    return f"shared across energies: {ps}  [global fit over {en}]"


def _fmt_seed(sd):
    runs = sd.get("runs") or {}
    what = "fitted values"
    if sd.get("layers") is not None:
        what = ("fitted values of " + ", ".join(sd["layers"])
                + (" + instrument" if sd.get("instrument", True) else ""))
    elif not sd.get("instrument", True):
        what = "fitted layer values (not instrument)"
    return (f"start from {sd['model']} {what} ({sd.get('criteria', 'best')} run; "
            f"{len(runs)} energies" + ("" if runs else ", resolved on save") + ")")


def _fmt_override(o, r=None):
    parts = []
    if "sld_real" in o or "sld_imag" in o:
        off = o.get("sld_offset") or (r.layer(o["layer"]).sld_offset
                                      if r is not None and o["layer"] in r.layer_order
                                      else None)
        sld = ", ".join(f"{k[4:]}={o[k]:g}" for k in ("sld_real", "sld_imag") if k in o)
        parts.append(f"SLD start {sld} ({_fmt_off(off)})")
    elif o.get("sld_offset"):
        parts.append(f"SLD bounds tab {_fmt_off(o['sld_offset'])}")
    for k in ("thickness", "roughness"):
        if k in o:
            parts.append(f"{k}={o[k]:g}")
    return f"@ {o['energy']:g} eV  {o['layer']}: " + "; ".join(parts)


def diff(a, b):
    """Human-readable list of differences a → b."""
    out = []
    if a.layer_order != b.layer_order:
        out.append(f"layer order: {' / '.join(a.layer_order)}  →  "
                   f"{' / '.join(b.layer_order)}")
    an, bn = set(a.layer_order), set(b.layer_order)
    for n in b.layer_order:
        if n not in an:
            i = b.index(n)
            where = (f"above {b.layers[i + 1].name}" if i + 1 < len(b.layers)
                     else f"below {b.layers[i - 1].name}")
            out.append(f"+ {n} ({where}): {_layer_summary(b.layer(n))}")
    for n in a.layer_order:
        if n not in bn:
            out.append(f"- {n}")
    for n in b.layer_order:
        if n in an:
            la, lb = a.layer(n).to_json(), b.layer(n).to_json()
            for k in sorted(set(la) | set(lb)):
                if la.get(k) != lb.get(k):
                    out.append(f"~ {n}.{k}: {la.get(k)} → {lb.get(k)}")
    ia, ib = a.instrument.to_json(), b.instrument.to_json()
    for k in ia:
        if ia[k] != ib[k]:
            out.append(f"~ instrument.{k}: {ia[k]} → {ib[k]}")
    ka = {(o["energy"], o["layer"]): o for o in a.overrides}
    kb = {(o["energy"], o["layer"]): o for o in b.overrides}
    for k in sorted(set(ka) | set(kb)):
        if k not in ka:
            out.append("+ override " + _fmt_override(kb[k], b))
        elif k not in kb:
            out.append("- override " + _fmt_override(ka[k], a))
        elif ka[k] != kb[k]:
            out.append("~ override " + _fmt_override(kb[k], b))
    if a.links != b.links:
        out.append(("~ links " + _fmt_links(b.links)) if b.links else "- links")
    _sk = lambda sd: {k: v for k, v in (sd or {}).items() if k != "runs"}
    if _sk(a.seed) != _sk(b.seed):
        out.append(("~ seed " + _fmt_seed(b.seed)) if b.seed else "- seed")
    return out or ["(no differences)"]


def _layer_summary(l):
    return (f"material={l.material}, thick={l.thickness:g} "
            f"{_fmt_b(l.thickness_bounds)}, rough={l.roughness:g} "
            f"{_fmt_b(l.roughness_bounds)}, SLD {_fmt_off(l.sld_offset)}")
