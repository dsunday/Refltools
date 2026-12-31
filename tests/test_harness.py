"""
Tests for rsoxr_harness.  Plain asserts; run either way:

    python tests/test_harness.py            (refnxlocal env, no pytest needed)
    pytest tests/test_harness.py

Real JAXNS sampling on CPU is very slow (~100 likelihood evals/s), so
test_jaxns_job_cache_and_skip only runs with RSOXR_SLOW=1; JAXNS itself is
validated on GPU against notebook caches (milestone M4 gate).
"""

import json
import os
import shutil
import sys
import tempfile
import traceback

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from rsoxr_harness import (FitProject, ProjectError, LayerSpec,  # noqa: E402
                           ModelRecipe, pm_offset, free_parameter_table)
from rsoxr_harness import recipe as R  # noqa: E402
from rsoxr_harness.materials import MaterialSource, resolve, load_table  # noqa: E402
from rsoxr_harness.testing import make_synthetic_project, base_recipe  # noqa: E402


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


_TMP = {}


def synthetic():
    """One synthetic project shared by the tests in this run."""
    if "proj" not in _TMP:
        d = tempfile.mkdtemp(prefix="rsoxr_harness_test_")
        _TMP["dir"] = d
        _TMP["proj"] = make_synthetic_project(d)
    return FitProject.open(_TMP["proj"].path)


# ---------------------------------------------------------------------------
# M1: recipes
# ---------------------------------------------------------------------------

def test_recipe_json_roundtrip():
    r = base_recipe()
    d = json.loads(json.dumps(r.to_json()))
    r2 = ModelRecipe.from_json(d)
    assert r2.to_json() == r.to_json()
    assert r2.physics_hash() == r.physics_hash()
    assert isinstance(r2.layer("Film").thickness_bounds, tuple)


def test_add_layer_above_below_like():
    r = base_recipe()
    r2 = R.add_layer(r, "Film2", above="Film", like="Film", thickness=20,
                     thickness_bounds=(5, 40, True), material="Film")
    assert r2.layer_order == ["air", "Film2", "Film", "SiO2", "Si"]
    assert r2.layer("Film2").roughness == r.layer("Film").roughness   # inherited
    assert r2.layer("Film2").thickness == 20
    assert r.layer_order == ["air", "Film", "SiO2", "Si"]              # untouched
    r3 = R.add_layer(r, "Inter", below="Film", material="Film", thickness=10)
    assert r3.layer_order == ["air", "Film", "Inter", "SiO2", "Si"]
    _raises(ValueError, R.add_layer, r, "Film", above="SiO2")
    _raises(KeyError, R.add_layer, r, "X", above="Nope")
    _raises(ValueError, R.add_layer, r, "X", above="Film", below="Film")
    _raises(ValueError, R.add_layer, r, "X", above="Film", thicknes=3)


def test_other_ops_and_derive():
    r = base_recipe()
    r2 = R.derive(r, "Model2", [
        {"op": "add_layer", "name": "Film2", "above": "Film", "like": "Film",
         "thickness": 20, "thickness_bounds": [5, 40, True]},
        {"op": "set_layer", "layer": "Film", "sld_offset": {"real": [-1, 1, True],
                                                            "imag": [-1, 1, True]}},
        {"op": "set_instrument", "vary_bkg": False},
    ], description="two films")
    assert r2.parent == "Model1" and r2.name == "Model2" and len(r2.ops) == 3
    assert r2.layer("Film").sld_offset["real"] == (-1.0, 1.0, True)
    assert r2.layer("Film2").sld_offset["real"] == (-2.0, 2.0, True)
    assert r2.instrument.vary_bkg is False
    assert R.remove_layer(r2, "Film2").layer_order == r.layer_order
    m = R.move_layer(r2, "Film2", below="Film")
    assert m.layer_order == ["air", "Film", "Film2", "SiO2", "Si"]
    rn = R.rename_layer(r, "Film", "PTD")
    assert "PTD" in rn.layer_order and rn.layer("PTD").material == "Film"
    sm = R.set_material(r, "Film", "SiO2")
    assert sm.layer("Film").material == "SiO2"
    cl = R.set_layer(r, "SiO2", thickness_bounds=None)
    assert cl.layer("SiO2").thickness_bounds is None
    _raises(ValueError, R.apply_op, r, {"op": "explode"})


def test_diff_text():
    r = base_recipe()
    r2 = R.derive(r, "Model2", [{"op": "add_layer", "name": "Film2",
                                 "above": "Film", "like": "Film"}])
    d = "\n".join(R.diff(r, r2))
    assert "+ Film2 (above Film)" in d and "layer order" in d
    r3 = R.set_layer(r, "Film", roughness_bounds=(1, 20, True))
    assert any("Film.roughness_bounds" in s for s in R.diff(r, r3))
    assert R.diff(r, r) == ["(no differences)"]
    assert "Film" in R.layer_table(r2)


def test_validation():
    r = base_recipe()
    bad = R.set_layer(r, "Film", thickness=500)
    errs, _ = R.validate(bad)
    assert any("outside" in e for e in errs)
    bad = R.set_layer(r, "Film", sld_offset={"real": (2, 2, True)})
    errs, _ = R.validate(bad)
    assert any("hi > lo" in e for e in errs)
    errs, _ = R.validate(r, known_materials={"Film", "Si"})
    assert any("SiO2" in e for e in errs)
    errs, warns = R.validate(R.move_layer(r, "air", below="Si"))
    assert not errs and any("top layer" in w for w in warns)


# ---------------------------------------------------------------------------
# M1: materials
# ---------------------------------------------------------------------------

def test_material_resolve_file_and_formula():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    si = resolve(MaterialSource("file", path=os.path.join(here, "OC/Si_SLD.txt")),
                 [285.0])
    assert si.shape[1] == 3 and si[0, 0] < 285 < si[-1, 0]
    f = resolve(MaterialSource("formula", formula="SiO2", density=2.2),
                [280.0, 290.0])
    assert f.shape[1] == 3 and f[0, 0] < 280 and f[-1, 0] > 290
    assert np.all(np.isfinite(f)) and f[:, 1].max() > 0
    _raises(ValueError, MaterialSource, "formula", formula="SiO2")
    _raises(ValueError, MaterialSource, "nonsense", path="x")


def test_load_table_csv_header():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "t.csv")
        with open(p, "w") as fh:
            fh.write("Energy_eV,Real_SLD,Imag_SLD\n290,1,2\n280,3,4\n")
        a = load_table(p)
        assert a.shape == (2, 3) and a[0, 0] == 280       # sorted
    finally:
        shutil.rmtree(d)


# ---------------------------------------------------------------------------
# M1: project + build
# ---------------------------------------------------------------------------

def test_project_models_and_build():
    p = synthetic()
    assert p.energies == [280.0, 285.0, 290.0]
    if "Model1" not in p.model_names:
        p.add_model(base_recipe())
    _raises(ProjectError, p.add_model, base_recipe())               # exists
    r2 = p.derive("Model1", "Model2", [
        {"op": "add_layer", "name": "Film2", "above": "Film", "like": "Film",
         "thickness": 20, "thickness_bounds": [5, 40, True]}],
        description="film split", overwrite=True)
    assert p.lineage("Model2") == ["Model1", "Model2"]
    p2 = FitProject.open(p.path)                                     # persisted
    assert p2.get_model("Model2").to_json() == r2.to_json()
    assert "Model2" in p2.models_table()
    assert "+ Film2" in p2.show_model("Model2")

    b1 = p2.build_objectives("Model1")
    b2 = p2.build_objectives("Model2", energies=[285])
    assert sorted(b1["objectives"]) == [280.0, 285.0, 290.0]
    assert list(b2["objectives"]) == [285.0]
    n1 = len(b1["objectives"][285.0].varying_parameters())
    n2 = len(b2["objectives"][285.0].varying_parameters())
    # Film2 adds thick, rough, sld, isld; Model1: Film 4 + SiO2 2 + scale + bkg
    assert n1 == 8 and n2 == 12, (n1, n2)

    # SOG2-style alias: Film2 seeded from the Film table at each energy
    names = {row[0]: row for row in free_parameter_table(b2["objectives"][285.0])}
    arr = p2.material_array("Film")
    re285 = np.interp(285.0, arr[:, 0], arr[:, 1])
    for lay in ("Film", "Film2"):
        _, v, lo, hi = names[f"{lay} - sld"]
        assert abs(v - re285) < 1e-9 and abs(lo - (re285 - 2)) < 1e-9, (lay, v, lo)
    assert "Film2 - thick" in names and names["Film2 - thick"][2:] == (5.0, 40.0)


def test_point_mask():
    d = tempfile.mkdtemp(prefix="rsoxr_harness_mask_")
    try:
        p = make_synthetic_project(d)
        p.add_model(base_recipe())
        data, _ = p.load_data()
        q = np.asarray(data[285.0]._x)
        n0 = q.size
        got = p.mask_points(285, [q[10] + 1e-5, q[20]], note="t")
        assert np.allclose(got, [q[10], q[20]])
        p.mask_points(285, [q[10]])                                   # no duplicate
        _raises(ProjectError, p.mask_points, 285, [q[10] + 0.01])     # nothing near
        p2 = FitProject.open(p.path)                                  # persisted
        assert len(p2.point_mask_table()) == 2
        obj = p2.build_objectives("Model1", energies=[285])["objectives"][285.0]
        assert len(obj.data.x) == n0 - 2 and q[10] not in obj.data.x
        obj280 = p2.build_objectives("Model1", energies=[280])["objectives"][280.0]
        assert len(obj280.data.x) == len(data[280.0]._x)               # other energies intact
        p2.clear_point_mask(285)
        assert p2.point_mask_table() == []
        assert len(p2.build_objectives("Model1", energies=[285])
                   ["objectives"][285.0].data.x) == n0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_energy_exclusion():
    import h5py
    from rsoxr_harness.analysis import h5_energies
    d = tempfile.mkdtemp(prefix="rsoxr_harness_excl_")
    try:
        p = make_synthetic_project(d)
        p.add_model(base_recipe())
        with h5py.File(p.h5_path, "a") as f:                          # stand-in fits
            for e in ("280.0", "285.0"):
                f.require_group(f"Synth/{e}/Model1/run_0").attrs["chi_sq_final"] = 1.0
        out = p.exclude_energy(285, note="bad stitch")
        assert out["energy"] == 285.0
        assert out["moved_h5_groups"] == ["Synth/285.0 -> Synth_excluded/285.0"]
        p2 = FitProject.open(p.path)                                  # persisted
        assert p2.energies == [280.0, 290.0]
        assert p2.excluded_energies() == [(285.0, "bad stitch")]
        data, elist = p2.load_data()
        assert elist == [280.0, 290.0] and 285.0 not in data
        _raises(ProjectError, p2.select_energies, [285])
        assert sorted(p2.build_objectives("Model1")["objectives"]) == [280.0, 290.0]
        assert h5_energies(p2.h5_path, "Synth") == [280.0]
        assert h5_energies(p2.h5_path, "Synth_excluded") == [285.0]
        back = p2.include_energy(285)
        assert back["moved_h5_groups"] == ["Synth_excluded/285.0 -> Synth/285.0"]
        p3 = FitProject.open(p.path)
        assert p3.energies == [280.0, 285.0, 290.0] and p3.excluded_energies() == []
        assert h5_energies(p3.h5_path, "Synth") == [280.0, 285.0]
        _raises(ProjectError, p3.include_energy, 285)                 # not excluded
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_build_bad_energy_and_missing_material():
    p = synthetic()
    if "Model1" not in p.model_names:
        p.add_model(base_recipe())
    _raises(ProjectError, p.build_objectives, "Model1", energies=[300])
    bad = R.set_material(p.get_model("Model1"), "Film", "Unobtainium")
    bad.name = "Bad"
    _raises(ProjectError, p.add_model, bad)


def test_energy_overrides():
    r = base_recipe()
    r2 = R.set_energy_override(r, "Film", energy=285, sld_real=5.0, sld_imag=0.3)
    r2 = R.set_energy_override(r2, "Film", energy=285, thickness=250)      # merges
    assert len(r2.overrides) == 1 and r2.overrides[0]["thickness"] == 250
    assert r2.physics_hash() != r.physics_hash()
    assert ModelRecipe.from_json(json.loads(json.dumps(r2.to_json()))).overrides == r2.overrides
    assert "override @ 285 eV" in R.layer_table(r2)
    assert any(s.startswith("+ override") for s in R.diff(r, r2))
    assert R.rename_layer(r2, "Film", "PTD").overrides[0]["layer"] == "PTD"
    assert R.remove_layer(r2, "Film").overrides == []
    assert R.clear_energy_override(r2, "Film").overrides == []
    errs, _ = R.validate(R.set_energy_override(r, "Film", energy=285, thickness=999))
    assert any("outside" in e for e in errs)
    _raises(ValueError, R.set_energy_override, r, "Film", energy=285, colour=1)

    p = synthetic()
    if "OvrModel" not in p.model_names:
        m = R.set_energy_override(base_recipe("OvrModel"), "Film", energy=285,
                                  sld_real=5.0, sld_imag=0.3)
        p.add_model(m)
    objs = p.build_objectives("OvrModel")["objectives"]
    t = {n: (v, lo, hi) for n, v, lo, hi in free_parameter_table(objs[285.0])}
    assert t["Film - sld"] == (5.0, 3.0, 7.0), t["Film - sld"]          # ±2 re-centred
    assert t["Film - isld"] == (0.3, 0.0, 2.3), t["Film - isld"]        # lo clamped at 0
    t280 = {n: v for n, v, *_ in free_parameter_table(objs[280.0])}
    assert abs(t280["Film - sld"] - 5.0) > 1                             # other energies untouched
    bad = R.set_energy_override(base_recipe("OvrBad"), "Film", energy=300, sld_real=1)
    e = _raises(ProjectError, p.add_model, bad)
    assert "no data at that energy" in str(e)
    r3, changes = p.edit_model("OvrModel", [{"op": "clear_energy_override"}])
    assert r3.overrides == [] and any("- override" in c for c in changes)


def test_cli_m1():
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if "Model1" not in p.model_names:
        p.add_model(base_recipe())
    assert main(["models", "-p", p.path]) == 0
    assert main(["show", "-p", p.path, "Model1"]) == 0
    assert main(["build", "-p", p.path, "Model1", "--check", "--energies", "285"]) == 0
    assert main(["build", "-p", p.path, "Model1", "--energies", "300"]) == 2


# ---------------------------------------------------------------------------
# M2: jobs + fitting (CPU, tiny settings)
# ---------------------------------------------------------------------------

_TINY = ["--cpu", "--popsize", "16", "--gens", "40", "--tol", "0"]


def _m1(p):
    if "Model1" not in p.model_names:
        p.add_model(base_recipe())


def test_fit_job_foreground():
    import h5py
    from rsoxr_harness import jobs as J
    from rsoxr_harness.__main__ import main
    p = synthetic()
    _m1(p)
    rc = main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY)
    assert rc == 0
    job = [j for j in J.list_jobs(p) if j["models"] == ["Model1"]][-1]
    assert job["status"] == "done", job
    out = job["outputs"]["Model1"]
    for e in ("280.0", "285.0", "290.0"):
        assert out["chi2"][e] < out["chi2_initial"][e], out
    assert p.has_fits("Model1")
    with h5py.File(p.h5_path, "r") as f:
        run = f[f"Synth/285.0/Model1/run_{out['runs']['285.0']}"]
        assert run.attrs["recipe_hash"] == p.get_model("Model1").physics_hash()
        assert run.attrs["job_id"] == job["id"]
        assert np.all(np.isfinite(run["parameters/initial_values"][()]))
        assert np.isfinite(run.attrs["chi_sq_initial"])
    # frozen now
    e = _raises(ProjectError, p.add_model, base_recipe(), overwrite=True)
    assert "frozen" in str(e)
    from rsoxr_harness.analysis import chi2_table
    t = chi2_table(p.h5_path, "Synth", ["Model1"])
    assert list(t.index) == [280.0, 285.0, 290.0] and t.notna().all().all()


def test_concurrent_jobs_distinct_runs():
    import h5py
    from rsoxr_harness import jobs as J
    p = synthetic()
    _m1(p)
    params = dict(p.settings("fit"), popsize=8, n_generations=20, tol=0)
    ja = J.new_job(p, "fit", ["Model1"], [285.0], params, "cpu")
    jb = J.new_job(p, "fit", ["Model1"], [285.0], params, "cpu")
    pa, pb = J.launch(p, ja), J.launch(p, jb)
    assert pa.wait(timeout=600) == 0 and pb.wait(timeout=600) == 0
    ra = J.read_job(p, ja["id"])["outputs"]["Model1"]["runs"]["285.0"]
    rb = J.read_job(p, jb["id"])["outputs"]["Model1"]["runs"]["285.0"]
    assert ra != rb, (ra, rb)
    with h5py.File(p.h5_path, "r") as f:
        g = f["Synth/285.0/Model1"]
        ids = {g[f"run_{r}"].attrs["job_id"] for r in (ra, rb)}
    assert ids == {ja["id"], jb["id"]}


def test_failing_job_records_traceback():
    from rsoxr_harness import jobs as J
    p = synthetic()
    _m1(p)
    tmp = os.path.join(_TMP["dir"], "doomed.csv")
    np.savetxt(tmp, p.material_array("Film"), delimiter=",")
    p.add_material("Doomed", kind="file", path=tmp)
    r = R.set_material(p.get_model("Model1"), "Film", "Doomed")
    r.name, r.parent = "DoomedModel", None
    p.add_model(r, overwrite=True)
    os.remove(tmp)
    job = J.new_job(p, "fit", ["DoomedModel"], [285.0],
                    dict(p.settings("fit"), popsize=8, n_generations=5), "cpu")
    J.launch(p, job, detach=False, echo=False)
    job = J.read_job(p, job["id"])
    assert job["status"] == "failed", job["status"]
    assert "FileNotFoundError" in job["error"]
    assert "FileNotFoundError" in J.tail(job["log"], 50)
    assert "failed" in J.status_table(p)


def test_cancel_and_crash_detection():
    from rsoxr_harness import jobs as J
    p = synthetic()
    _m1(p)
    job = J.new_job(p, "fit", ["Model1"], [285.0],
                    dict(p.settings("fit"), popsize=16, n_generations=100000,
                         tol=0), "cpu")
    proc = J.launch(p, job)
    import time
    for _ in range(60):
        if J.read_job(p, job["id"])["status"] == "running":
            break
        time.sleep(0.5)
    assert J.cancel(p, job["id"])["status"] == "cancelled"
    proc.wait(timeout=60)
    assert J.read_job(p, job["id"])["status"] == "cancelled"
    # a 'running' record whose process is gone → crashed
    ghost = J.new_job(p, "fit", ["Model1"], [285.0], {}, "cpu")
    J.update_job(p, ghost["id"], status="running", pid=proc.pid)
    st = {j["id"]: j["status"] for j in J.list_jobs(p)}
    assert st[ghost["id"]] == "crashed"


# ---------------------------------------------------------------------------
# M3: plots + SLD export
# ---------------------------------------------------------------------------

def _two_fitted_models(p):
    from rsoxr_harness.__main__ import main
    _m1(p)
    if not p.has_fits("Model1"):
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    if "Model2" not in p.model_names:
        p.derive("Model1", "Model2", [
            {"op": "add_layer", "name": "Film2", "above": "Film", "like": "Film",
             "thickness": 20, "thickness_bounds": [5, 40, True]},
            {"op": "set_layer", "layer": "Film", "thickness": 230,
             "thickness_bounds": [200, 260, True]}])
    if not p.has_fits("Model2"):
        assert main(["run", "fit", "-p", p.path, "--models", "Model2"] + _TINY) == 0


def test_seed_from_fit():
    from rsoxr_harness.analysis import param_table
    p = synthetic()
    _two_fitted_models(p)                         # Model1 fitted at 280/285/290
    fit = param_table(p.h5_path, "Synth", ["Model1"])
    best = {(r.energy, r.param): r.value for r in fit.itertuples()}
    # wider thickness bounds, start from Model1's fit
    r = p.derive("Model1", "SeedA", [
        {"op": "set_layer", "layer": "Film", "thickness_bounds": [200, 300, True]},
        {"op": "set_layer", "layer": "SiO2", "roughness": 3, "roughness_bounds": [1, 6, False]}],
        seed_from="Model1", overwrite=True)
    assert r.seed["model"] == "Model1" and sorted(r.seed["runs"]) == ["280.0", "285.0", "290.0"]
    assert "seed start from Model1" in p.show_model("SeedA")
    assert r.physics_hash() != R.seed_from_fit(r, None).physics_hash()
    b = p.build_objectives("SeedA")
    assert b["seed_report"]["seeded"] and not b["seed_report"]["clipped"]
    for e, o in b["objectives"].items():
        vals = {q.name: q for q in o.parameters.flattened()}
        for n in ("Film - thick", "Film - sld", "Film - isld", "SiO2 - thick", "scale", "bkg"):
            assert np.isclose(vals[n].value, best[(e, n)]), (e, n)
        assert vals["SiO2 - rough"].value == 3 and not vals["SiO2 - rough"].vary   # fixed: untouched
        assert o.chisqr() < p.build_objectives("Model1", [e])["objectives"][e].chisqr()
    # tight bounds that exclude the fitted thickness → clipped and reported
    ft = best[(285.0, "Film - thick")]
    lo = round(ft) + 3
    r2 = p.derive("Model1", "SeedB", [
        {"op": "set_layer", "layer": "Film", "thickness": lo + 1,
         "thickness_bounds": [lo, lo + 10, True]},
        {"op": "set_energy_override", "layer": "Film", "energy": 290, "thickness": lo + 5}],
        seed_from="Model1", overwrite=True)
    b2 = p.build_objectives("SeedB")
    cl = b2["seed_report"]["clipped"][285.0]
    assert cl[0][0] == "Film - thick" and np.isclose(
        {q.name: q.value for q in b2["objectives"][285.0].parameters.flattened()}["Film - thick"], lo)
    t290 = {q.name: q.value for q in b2["objectives"][290.0].parameters.flattened()}
    assert t290["Film - thick"] == lo + 5                                       # override wins
    # layer-selective seed: only SiO2 (+ instrument) from Model1; Film from the recipe
    r3 = p.derive("Model1", "SeedL", [
        {"op": "set_layer", "layer": "Film", "thickness": 240, "thickness_bounds": [200, 300, True]}],
        seed_from="Model1", seed_layers=["SiO2"], overwrite=True)
    assert r3.seed["layers"] == ["SiO2"] and r3.seed["instrument"] is True
    assert "fitted values of SiO2 + instrument" in p.show_model("SeedL")
    assert r3.physics_hash() != R.seed_from_fit(r3, "Model1").physics_hash()
    b3 = p.build_objectives("SeedL")
    for e, o in b3["objectives"].items():
        v = {q.name: q.value for q in o.parameters.flattened()}
        assert v["Film - thick"] == 240
        for n in ("SiO2 - thick", "scale", "bkg"):
            assert np.isclose(v[n], best[(e, n)]), (e, n)
    r4 = p.derive("Model1", "SeedL2", [], seed_from="Model1", seed_layers=["SiO2"],
                  seed_instrument=False, overwrite=True)
    b4 = p.build_objectives("SeedL2")
    v = {q.name: q.value for q in b4["objectives"][285.0].parameters.flattened()}
    assert v["scale"] == p.get_model("Model1").instrument.scale
    # derive without seed_from drops the parent's seed
    assert p.derive("SeedL", "NoSeed", [], overwrite=True).seed is None
    _raises(KeyError, R.seed_from_fit, r3, "Model1", layers=["Nope"])
    # parent without fits cannot seed
    p.derive("Model1", "Unfit", [], overwrite=True)
    _raises(ProjectError, p.derive, "Model1", "SeedC", [], seed_from="Unfit")


def test_cmaes_per_energy_start():
    """Each energy must start CMA-ES from its own values (not energy 0's) and
    never come back worse than that start (regression: shared start vector)."""
    from gpu_sweep_optimizer import gpu_fit_models_cmaes, gpu_fit_models_cmaes_multistart
    p = synthetic()
    _two_fitted_models(p)
    p.derive("Model1", "SeedCMA", [], seed_from="Model1", overwrite=True)
    objs = p.build_objectives("SeedCMA")["objectives"]
    e0 = sorted(objs)[0]
    for q in objs[e0].varying_parameters():          # spoil ONLY the first energy's start
        if q.name in ("Film - thick", "Film - sld"):
            q.value = q.bounds.lb
    # χ² on the GPU builder's own (float64) scale — the scale best_chisqr uses
    import jax.numpy as jnp
    from gpu_reflect import ModelsBatchBuilder, extract_free_params
    b = ModelsBatchBuilder(objs, sorted(objs))
    b.use_f32_abeles = False
    x0 = np.stack([[q.value for q in extract_free_params(o)] for o in b.objectives])
    start = dict(zip(b.energies, np.array(b.fitness_jax(jnp.array(x0[:, None, :])))[:, 0]))
    assert start[e0] > 10 * min(start[e] for e in objs if e != e0)
    for fn, kw in ((gpu_fit_models_cmaes, {}), (gpu_fit_models_cmaes_multistart, {"n_restarts": 2})):
        r = fn(objs, popsize=8, n_generations=2, tol=0, seed=1, **kw)
        for e in objs:
            assert r["best_chisqr"][e] <= start[e] * (1 + 1e-6), (fn.__name__, e, r["best_chisqr"][e], start[e])


def test_kk_check():
    """KK check: a formula's own tabulated SLD is consistent with itself (and
    the fitted density recovers the input); a bump added to Re is flagged."""
    from rsoxr_harness import kk as K
    p = synthetic()
    from Model_Setup import generate_sld_array_from_material
    E = np.arange(270.0, 320.0, 1.0)
    ref = np.asarray(generate_sld_array_from_material("C8H8", 1.05, E, probe="x-ray"))[:, :3]
    d = os.path.join(p.path, "kk_test")
    os.makedirs(d, exist_ok=True)
    good = os.path.join(d, "ps_formula.csv")
    np.savetxt(good, ref, delimiter=",", header="E,Re,Im", comments="")
    s = K.kk_check(p, good, "C8H8", density_range=(0.8, 1.4), name="good")
    assert abs(s["density"] - 1.05) < 0.05, s["density"]
    assert s["rms_over_span"] < 0.10 and s["verdict"] == "consistent", s
    bad = ref.copy()
    bad[(bad[:, 0] >= 300) & (bad[:, 0] <= 303), 1] += 4.0
    badf = os.path.join(d, "ps_bump.csv")
    np.savetxt(badf, bad, delimiter=",", header="E,Re,Im", comments="")
    s2 = K.kk_check(p, badf, "C8H8", density=1.05, name="bump", tol=2.0)
    # the sampled edge step itself can exceed tol near 283–284 eV: compare with
    # the unperturbed table at the same density/tol
    s0 = K.kk_check(p, good, "C8H8", density=1.05, name="good_fixed", tol=2.0)
    new = set(s2["flagged_eV"]) - set(s0["flagged_eV"])
    assert new == {300.0, 301.0, 302.0, 303.0}, (s2["flagged_eV"], s0["flagged_eV"])
    assert s2["rms_d_re"] > s["rms_d_re"]
    assert K.kk_names(p) == ["bump", "good", "good_fixed"]
    summ, table, kk = K.load_kk(p, "bump")
    assert len(table) == len(E) and table.flag.sum() == len(s2["flagged_eV"]) and kk.shape[1] == 3
    from rsoxr_harness import plots as P
    _png_ok(P.plot_kk_check(p, ["good", "bump"]))
    from rsoxr_harness.__main__ import main
    assert main(["kk", "list", "-p", p.path]) == 0
    assert main(["kk", "show", "-p", p.path, "--name", "bump"]) == 0


def test_widen_stuck_sld():
    from rsoxr_harness.analysis import param_table
    p = synthetic()
    _two_fitted_models(p)
    fit = param_table(p.h5_path, "Synth", ["Model1"])
    fit = fit[fit.param.isin(["Film - sld", "Film - isld"])]
    # tol 100% → every varying SLD counts as near its closer bound
    r, rep = p.widen_stuck_sld("Model1", "Wide", "Film", step=1.0, tol_pct=100,
                               overwrite=True)
    assert r.seed["model"] == "Model1" and rep
    assert "SLD bounds tab" in p.show_model("Wide")
    b = p.build_objectives("Wide")
    m1 = p.build_objectives("Model1")
    for (e, part, v, lb, ub, side, nlo, nhi) in rep:
        pname = "Film - sld" if part == "real" else "Film - isld"
        q = {x.name: x for x in b["objectives"][e].parameters.flattened()}[pname]
        q1 = {x.name: x for x in m1["objectives"][e].parameters.flattened()}[pname]
        assert np.isclose(q.value, v), (e, part)                  # seeded, not reset
        if side == "upper":
            assert np.isclose(q.bounds.ub, q1.bounds.ub + 1) and np.isclose(q.bounds.lb, q1.bounds.lb)
        elif side == "lower":
            assert np.isclose(q.bounds.lb, q1.bounds.lb - 1) and np.isclose(q.bounds.ub, q1.bounds.ub)
    from rsoxr_harness.plots import plot_sld_vs_energy
    _png_ok(plot_sld_vs_energy(p, "Film", ["Model1"], show_bounds=True, bounds_from=["Wide"]))
    # chained widening: seeds from a model whose fit sits outside the grandparent's
    # window must not be clipped (overrides are applied before seeding)
    if not p.has_fits("Wide"):
        from rsoxr_harness.__main__ import main
        assert main(["run", "fit", "-p", p.path, "--models", "Wide"] + _TINY) == 0
    r2, _ = p.widen_stuck_sld("Wide", "Wide2", "Film", step=2.0, tol_pct=100, overwrite=True)
    fw = param_table(p.h5_path, "Synth", ["Wide"])
    bw = {(x.energy, x.param): x.value for x in fw.itertuples()}
    b2 = p.build_objectives("Wide2")
    assert not b2["seed_report"]["clipped"]
    for e, o in b2["objectives"].items():
        for q in o.parameters.flattened():
            if q.vary:
                assert np.isclose(q.value, bw[(e, q.name)]), (e, q.name)
    # tol 0 → nothing widened, still seeded
    r0, rep0 = p.widen_stuck_sld("Model1", "Wide0", "Film", tol_pct=0, overwrite=True)
    assert not rep0 and not r0.overrides
    # a layer without sld_offset cannot be widened
    _raises(ProjectError, p.widen_stuck_sld, "Model1", "WideX", "SiO2")


def test_link_recipe_ops():
    r = base_recipe()
    assert not r.is_linked
    g = R.derive(r, "G", [{"op": "link", "layer": "Film", "params": ["roughness", "thickness"]}])
    assert g.is_linked and g.links == {"params": {"Film": ["thickness", "roughness"]},
                                       "energies": None}
    assert ModelRecipe.from_json(json.loads(json.dumps(g.to_json()))).to_json() == g.to_json()
    assert g.physics_hash() != r.physics_hash()
    assert "shared across energies: Film thickness+roughness" in R.layer_table(g)
    assert any("links" in d for d in R.diff(r, g))
    assert R.rename_layer(g, "Film", "PTD").links["params"] == {"PTD": ["thickness", "roughness"]}
    assert R.remove_layer(g, "Film").links is None
    assert R.unlink(g, "Film", "roughness").links["params"] == {"Film": ["thickness"]}
    assert R.unlink(g).links is None
    _raises(ValueError, R.link, r, "Film", ["sld"])
    _raises(KeyError, R.link, r, "Nope")
    bad = R.set_energy_override(g, "Film", energy=285, thickness=240)
    assert any("override sets its start" in e for e in R.validate(bad)[0])
    one = R.link_energies(g, [285])
    assert any("at least 2" in e for e in R.validate(one)[0])
    ge = R.link_energies(g, [290], erange=(279, 286))
    assert ge.links["energies"] == [290.0, {"erange": [279.0, 286.0]}]


def test_global_build_and_fit():
    import h5py
    from rsoxr_harness.__main__ import main
    from rsoxr_harness.analysis import param_table, _pick_run, chi2_table
    p = synthetic()
    _m1(p)
    p.derive("Model1", "G1", [{"op": "link", "layer": "Film"},
                              {"op": "link", "layer": "SiO2", "params": "thickness"},
                              {"op": "link_energies", "erange": [279, 291]}],
             overwrite=True)
    assert p.get_model("G1").links["energies"] == [280.0, 285.0, 290.0]   # resolved on save
    b = p.build_global("G1")
    ck = b["checks"]
    assert ck["n_shared"] == 3 and ck["n_energies"] == 3
    assert ck["n_global"] == ck["n_independent"] - 2 * 3
    thick = b["shared_params"][("Film", "thickness")]
    assert all([c for c in st if c.name == "Film"][0].thick is thick for st in b["structures"])
    # linked models fit their own energy set only
    assert main(["run", "fit", "-p", p.path, "--models", "G1", "--energies", "285"] + _TINY) == 2
    assert main(["run", "fit", "-p", p.path, "--models", "G1"] + _TINY) == 0
    assert main(["run", "fit", "-p", p.path, "--models", "G1", "--seed", "3"] + _TINY) == 0
    pt = param_table(p.h5_path, "Synth", ["G1"], criteria="last")
    for n in ("Film - thick", "Film - rough", "SiO2 - thick"):
        v = pt[pt.param == n].value
        assert len(v) == 3 and np.allclose(v, v.iloc[0]), n          # one value everywhere
    assert pt[pt.param == "Film - sld"].value.nunique() == 3            # SLD per energy
    with h5py.File(p.h5_path, "r") as f:
        picks, totals = set(), set()
        for e in (280.0, 285.0, 290.0):
            mg = f[f"Synth/{e}/G1"]
            assert sorted(mg) == ["run_0", "run_1"]
            r = _pick_run(mg, "best")
            picks.add(r)
            totals.add(float(mg[r].attrs["global_chi2_total"]))
            assert json.loads(mg[r].attrs["global_energies"]) == [280.0, 285.0, 290.0]
        assert len(picks) == 1 and len(totals) == 1                    # same global run
        tot = totals.pop()
        other = "run_1" if picks == {"run_0"} else "run_0"
        assert tot <= float(f[f"Synth/280.0/G1/{other}"].attrs["global_chi2_total"])
    t = chi2_table(p.h5_path, "Synth", ["G1"], reduced=False)
    assert np.isclose(t["G1"].sum(), tot)
    # a later model can start from the global fit
    p.derive("G1", "G1s", [], seed_from="G1", overwrite=True)
    bs = p.build_global("G1s")
    best = param_table(p.h5_path, "Synth", ["G1"])
    assert np.isclose(bs["shared_params"][("Film", "thickness")].value,
                      best[best.param == "Film - thick"].value.iloc[0])
    assert np.isclose(bs["checks"]["chi2_total"], tot, rtol=1e-6)
    # a seeded global fit never ends above its start
    assert main(["run", "fit", "-p", p.path, "--models", "G1s"] + _TINY) == 0
    tot_s = chi2_table(p.h5_path, "Synth", ["G1s"], reduced=False)["G1s"].sum()
    assert tot_s <= tot * (1 + 1e-6), (tot_s, tot)


def test_global_cmaes_narrow_basin():
    """Seeded start in a narrow ~100-D basin, bound widths spanning 1e-2…1e3 and
    some optimum coordinates on their upper bound (one-sided bkg windows): the
    raw-σ / clip-then-tell loop never beat this start; the normalised, penalised
    loop must."""
    from rsoxr_harness.worker import global_cmaes, GLOBAL_SIGMA_SEEDED
    rng = np.random.default_rng(0)
    n = 120
    width = 10.0 ** rng.uniform(-2, 3, n)
    lb = rng.uniform(-1, 1, n) * width
    ub = lb + width
    xs = lb + rng.uniform(0.2, 0.8, n) * width
    on_ub = rng.random(n) < 0.15
    xs[on_ub] = ub[on_ub] + 0.01 * width[on_ub]          # optimum just past the bound

    class Quad:
        n_global = n
        bounds = np.stack([lb, ub], axis=1)

        def fitness(self, pop):
            z = (np.atleast_2d(pop) - xs) / (2e-3 * width)
            return 1e3 + np.sum(z ** 2, axis=1)

    x0 = np.clip(xs + 3e-3 * width * rng.standard_normal(n), lb, ub)
    f = Quad()
    c0 = float(f.fitness(x0)[0])
    x, c, info = global_cmaes(f, x0, 64, 400, tol=0, sigma_init=GLOBAL_SIGMA_SEEDED,
                              verbose=False)
    assert np.all((x >= lb) & (x <= ub))
    assert c < c0 - 0.5 * (c0 - 1e3 - np.sum(((np.clip(xs, lb, ub) - xs) / (2e-3 * width)) ** 2)), (c, c0)


def test_global_cmaes_device_loop_matches_host():
    """The fori_loop (device) CMA-ES must reproduce the per-generation host loop: same keys, same penalised
    tell; blocks of check_every generations incl. a short remainder block."""
    import jax.numpy as jnp
    from rsoxr_harness.worker import global_cmaes, GLOBAL_SIGMA_SEEDED
    rng = np.random.default_rng(1)
    n = 20
    width = 10.0 ** rng.uniform(-1, 2, n)
    lb = rng.uniform(-1, 1, n) * width
    ub = lb + width
    xs = lb + rng.uniform(0.3, 1.05, n) * width          # some optima past the upper bound

    class Quad:
        n_global = n
        bounds = np.stack([lb, ub], axis=1)

        def fitness(self, pop):
            z = (np.atleast_2d(pop) - xs) / (0.05 * width)
            return 10.0 + np.sum(z ** 2, axis=1)

        def fitness_jax(self, pop):
            z = (pop - jnp.asarray(xs)) / (0.05 * jnp.asarray(width))
            return 10.0 + jnp.sum(z ** 2, axis=1)

    x0 = lb + 0.5 * width
    out = {}
    for mode in ("host", "device"):
        os.environ["REFLTOOLS_GLOBAL_CMAES"] = mode
        try:
            out[mode] = global_cmaes(Quad(), x0, 32, 130, tol=0, patience=10 ** 9, check_every=50,
                                     sigma_init=0.05, n_restarts=2, verbose=False)
        finally:
            os.environ.pop("REFLTOOLS_GLOBAL_CMAES", None)
    (xh, ch, ih), (xd, cd, idv) = out["host"], out["device"]
    assert ih["generations_run"] == idv["generations_run"] == 260, (ih, idv)
    assert abs(ch - cd) <= 1e-6 * max(ch, 1.0) and np.allclose(xh, xd, rtol=1e-6, atol=1e-9 * width.max()), (ch, cd)


def _stoich_table(path, formula="C8H8", density=1.05):
    """KK-self-consistent [E, Re, Im] table for a known formula/density."""
    from Model_Setup import generate_sld_array_from_material
    from rsoxr_harness.stoich import kk_sld
    E = np.arange(270.0, 331.0, 1.0)
    base = generate_sld_array_from_material(formula, density, E)
    tab = kk_sld(base, formula, density, [270.0, 330.0])
    tab = tab[np.isin(np.round(tab[:, 0], 6), np.round(E, 6))]
    np.savetxt(path, tab, delimiter=",", header="Energy_eV,Real_SLD,Imag_SLD", comments="")
    return tab


def test_stoich_spec():
    from rsoxr_harness.stoich import StoichSpec
    sp = StoichSpec(name="a", source="x.csv", atoms=["C", "H"], counts=[8, [4, 12, 2]],
                    density_range=(0.8, 1.5))
    assert sp.n_candidates() == 5 and sp.counts == [8, [4, 12, 2]]
    assert StoichSpec.from_json(json.loads(json.dumps(sp.to_json()))).to_json() == sp.to_json()
    fr = StoichSpec(name="f", source="x.csv", mode="fragments", fragments=["C8H8", "CH2"],
                    counts=[1, [0, 3]], density_range=(0.8, 1.5))
    assert fr.n_candidates() == 4
    _raises(ValueError, StoichSpec, name="b", source="x", atoms=["C"], counts=[1, 2])
    _raises(ValueError, StoichSpec, name="b", source="x", atoms=["C"], counts=[[5, 2]])
    _raises(ValueError, StoichSpec, name="b", source="x", mode="fragments", counts=[1])
    _raises(ValueError, StoichSpec, name="b", source="x", atoms=["C"], counts=[1],
            density_range=(2, 1))


def test_stoich_split_energy_mask():
    import kk_stoichiometry_fit as K
    from rsoxr_harness.stoich import StoichSpec, rmse_for
    E = np.array([270, 280, 284, 286, 290, 300, 310, 320, 330.0])
    m = K._energy_mask_bool(E, [(270, 284), (310, 330)])
    assert m.tolist() == [True, True, True, False, False, False, True, True, True]
    assert K._energy_mask_bool(E, (284, 300)).sum() == 4 and K._energy_mask_bool(E, None).all()
    assert K._mask_label([(270, 284), (310, 330)]) == "270–284 ∪ 310–330"
    sp = StoichSpec(name="m", source="x", atoms=["C", "H"], counts=[8, [4, 8]],
                    energy_mask=[[270, 284], [310, 330]])
    assert sp.energy_mask == [[270.0, 284.0], [310.0, 330.0]] and "∪" in sp.describe()
    assert StoichSpec(name="m", source="x", atoms=["C"], counts=[1],
                      energy_mask=(270, 284)).energy_mask == [270.0, 284.0]
    _raises(ValueError, StoichSpec, name="m", source="x", atoms=["C"], counts=[1],
            energy_mask=[[284, 270]])
    # a table that is only KK-consistent outside 284–310: the split mask ignores the bad middle
    d = tempfile.mkdtemp()
    tab = _stoich_table(os.path.join(d, "t.csv"))
    bad = tab.copy()
    mid = (bad[:, 0] > 284) & (bad[:, 0] < 310)
    bad[mid, 1] += 3.0
    full = rmse_for(bad, "C8H8", 1.05, [270, 330])
    split = rmse_for(bad, "C8H8", 1.05, [270, 330], [(270, 284), (310, 330)])
    assert full > 1.0 and split < 0.05, (full, split)


def test_stoich_chi2_intervals():
    from rsoxr_harness.__main__ import main
    from rsoxr_harness import plots as P, stoich as S
    p = synthetic()
    d = tempfile.mkdtemp()
    tab = _stoich_table(os.path.join(d, "t.csv"))
    noisy = tab.copy()
    rng = np.random.default_rng(1)
    sig = 0.05
    noisy[:, 1] += rng.normal(0, sig, size=len(tab))   # real only: imag feeds the KK input
    csv = os.path.join(p.path, "ps_sigma.csv")
    np.savetxt(csv, np.column_stack([noisy, np.full((len(tab), 2), sig)]), delimiter=",",
               header="Energy_eV,Real_SLD,Imag_SLD,Real_std,Imag_std", comments="")
    p.add_stoich(name="ps_sig", source=csv, atoms=["C", "H"], counts=[8, [4, 12]],
                 density_range=(0.8, 1.5), n_workers=4, overwrite=True)
    assert main(["stoich", "run", "ps_sig", "-p", p.path]) == 0
    assert main(["stoich", "chi2", "ps_sig", "-p", p.path, "--workers", "4"]) == 0
    import pandas as pd
    df = pd.read_csv(os.path.join(p.stoich_dir("ps_sig"), "chi2.csv"))
    with open(os.path.join(p.stoich_dir("ps_sig"), "chi2.json")) as fh:
        info = json.load(fh)
    assert info["best_formula"] == "C8H8" and abs(info["best_density"] - 1.05) < 0.01
    assert info["nu"] == info["n_points"] - 2
    assert 0.25 < info["birge_s2"] < 1.0, info      # ≈ ½: only the real half carries noise
    df, info, grid = S.load_chi2(p.stoich_dir("ps_sig"))
    iv, _, els = S.chi2_intervals(df, info, grid=grid)
    lo, best, hi, n = iv[1.0]["density"]
    assert lo < best < hi and n >= 1 and hi - lo < 0.01, iv[1.0]["density"]
    lo4, _, hi4, _ = iv[4.0]["density"]
    assert lo4 <= lo and hi4 >= hi and lo4 <= 1.05 <= hi4, iv[4.0]["density"]
    assert iv[4.0]["w_C"][3] >= iv[1.0]["w_C"][3]
    _png_ok(P.plot_stoich_chi2(p, "ps_sig"))
    _png_ok(P.plot_stoich_chi2_rows([(p, "ps_sig", "A"), (p, "ps_sig", "B")]))
    # a source without σ columns is refused
    _raises(ValueError, S.load_sigma, os.path.join(d, "t.csv"), tab[:, 0])


def test_stoich_cpu_cap():
    from rsoxr_harness import stoich as S
    cap = S.cpu_cap()
    assert cap == max(1, (os.cpu_count() or 2) // 2)
    assert S.resolve_workers(None) == cap and S.resolve_workers(10 ** 6) == cap
    assert S.resolve_workers(3, in_use=cap) == 1 and S.resolve_workers(None, in_use=cap - 2) == 2
    old = S._REGISTRY
    S._REGISTRY = os.path.join(tempfile.mkdtemp(), "reg.json")
    try:
        n = S.reserve_workers(None)
        assert n == cap and S.cpus_in_use() == cap
        S.release_workers()
        assert S.cpus_in_use() == 0
    finally:
        S._REGISTRY = old


def test_stoich_search_job_and_plots():
    from rsoxr_harness.__main__ import main
    from rsoxr_harness import plots as P, stoich as S
    p = synthetic()
    csv = os.path.join(p.path, "ps_true.csv")
    tab = _stoich_table(csv)
    p.add_stoich(name="ps_atoms", source=csv, atoms=["C", "H"], counts=[8, [4, 12, 2]],
                 density_range=(0.8, 1.5), n_workers=4, overwrite=True)
    p.add_stoich(name="ps_frag", source=csv, mode="fragments", fragments=["C8H8", "CH2"],
                 counts=[1, [0, 3]], density_range=(0.8, 1.5), n_workers=4, overwrite=True)
    assert main(["stoich", "run", "ps_atoms", "ps_frag", "-p", p.path]) == 0
    sa = S.load_result(p.stoich_dir("ps_atoms"))[0]
    b = S.final_best(sa)
    assert b["formula"] == "C8H8" and abs(b["density"] - 1.05) < 2e-3 and b["rmse"] < 1e-3, b
    assert sa["best"]["counts"] == {"C": 8, "H": 8}
    sf = S.final_best(S.load_result(p.stoich_dir("ps_frag"))[0])
    assert sf["formula"] in ("C8H8", "H8C8") and abs(sf["density"] - 1.05) < 2e-3, sf
    assert "C8H8" in p.stoich_table()
    assert main(["stoich", "show", "ps_atoms", "-p", p.path]) == 0
    # simulation without fitting reproduces the table
    assert S.rmse_for(tab, "C8H8", 1.05, [270, 330]) < 1e-3
    assert S.rmse_for(tab, "C8H12", 1.05, [270, 330]) > 10 * S.rmse_for(tab, "C8H8", 1.05, [270, 330])
    for path in (P.plot_stoich_results(p, "ps_atoms"),
                 P.plot_stoich_density(p, "ps_atoms"),
                 P.plot_stoich_counts(p, "ps_atoms"),
                 P.plot_stoich_counts(p, "ps_frag"),
                 P.plot_stoich_overlay(p, "ps_atoms", formulas=[("C8H10", 1.0)]),
                 P.plot_stoich_overlay(p, source=csv, formulas=[("C8H8", 1.05)])):
        _png_ok(path)
    assert main(["plot", "stoich-overlay", "-p", p.path, "--name", "ps_atoms",
                 "--sim", "C8H12:1.1"]) == 0
    acc, df, best, els = P.stoich_accepted(p, "ps_atoms", tol_pct=5)
    assert list(acc.formula) == ["C8H8"] and els == ["C", "H"]
    assert np.isclose(acc.w_C[0] + acc.w_H[0], 1.0)
    _png_ok(P.plot_stoich_accept(p, "ps_atoms", tol_pct=500))
    _raises(ProjectError, p.get_stoich, "nope")


def _png_ok(path):
    assert os.path.exists(path) and os.path.getsize(path) > 5000, path
    with open(path, "rb") as fh:
        assert fh.read(8) == b"\x89PNG\r\n\x1a\n"
    assert os.path.exists(os.path.splitext(path)[0] + ".json")


def test_all_plots_write_png():
    from rsoxr_harness import plots as P
    p = synthetic()
    _two_fitted_models(p)
    ms = ["Model1", "Model2"]
    _png_ok(P.plot_chi2_bar(p, ms))
    _png_ok(P.plot_chi2_bar(p, ms, metric="raw", log=True))
    _png_ok(P.plot_chi2_vs_energy(p, ms))
    _png_ok(P.plot_sld_vs_energy(p, "Film", ms, references=["Film"]))
    _png_ok(P.plot_sld_vs_energy(p, "Film2", ms, components=("imag",)))  # only Model2
    _png_ok(P.plot_parameter(p, "Film - thick", ms))
    _png_ok(P.plot_reflectivity_grid(p, ms, erange=(280, 290), ncols=2))
    _png_ok(P.plot_reflectivity_grid(p, ms, energies=[285], residuals=False, q4=True))
    _png_ok(P.plot_sld_profiles(p, ms, references=["Film"]))
    _raises(KeyError, P.plot_sld_vs_energy, p, "Nope", ms)
    _raises(KeyError, P.plot_chi2_bar, p, ["Model9"])
    _raises(KeyError, P.plot_reflectivity_grid, p, ms, energies=[300])


def test_sld_export_roundtrip_and_register():
    from Model_Setup import load_material_sld_array
    from rsoxr_harness import plots as P
    from rsoxr_harness.analysis import param_table
    p = synthetic()
    _two_fitted_models(p)
    path = P.export_sld(p, "Model2", "Film", register_as="Film_M2fit")
    arr = load_material_sld_array(path, verbose=False)
    t = param_table(p.h5_path, "Synth", ["Model2"])
    want = t[t.param == "Film - sld"].sort_values("energy")["value"].values
    assert arr.shape == (3, 3) and np.allclose(arr[:, 1], want)
    assert FitProject.open(p.path).material("Film_M2fit").kind == "fit_csv"
    # exact-name matching: exporting 'Film' must not pick up 'Film2'
    f2 = P.export_sld(p, "Model2", "Film2")
    assert not np.allclose(load_material_sld_array(f2, verbose=False)[:, 1], arr[:, 1])


def test_cli_plots():
    from rsoxr_harness.__main__ import main
    p = synthetic()
    _two_fitted_models(p)
    base = ["-p", p.path, "--models", "Model1", "Model2"]
    assert main(["plot", "chi2"] + base) == 0
    assert main(["plot", "sld-energy"] + base + ["--layer", "Film", "--ref", "Film"]) == 0
    assert main(["plot", "refl"] + base + ["--energies", "285"]) == 0
    assert main(["plot", "sld-energy"] + base + ["--layer", "Nope"]) == 2
    assert main(["fits", "-p", p.path, "--per-energy"]) == 0


# ---------------------------------------------------------------------------
# M4: uncertainty (CPU, tiny settings)
# ---------------------------------------------------------------------------

_TINY_JAXNS = {"num_live_points": 25, "max_samples": 600, "seed": 0, "parallel_chunk": 2,
               "n_posterior_samples": 200, "normalize": True}
_TINY_NUTS = {"n_chains": 2, "n_warmup": 50, "samples_per_chunk": 50,
              "min_samples": 50, "max_samples": 100, "rhat_threshold": 1.5,
              "ess_min": 5, "normalize": True, "seed": 0}


def _sample(p, kind, model, energies, params, **extra):
    from rsoxr_harness import jobs as J
    job = J.new_job(p, kind, [model], energies, dict(params, **extra), "cpu")
    J.launch(p, job, detach=False, echo=False)
    job = J.read_job(p, job["id"])
    assert job["status"] == "done", J.tail(job["log"], 40)
    return job


def test_load_best_reproduces_stored_chi2():
    import h5py
    from rsoxr_harness.analysis import _pick_run
    p = synthetic()
    _two_fitted_models(p)
    b = p.load_best("Model2")
    assert b["source"] == "recipe" and sorted(b["objectives"]) == [280.0, 285.0, 290.0]
    with h5py.File(p.h5_path, "r") as f:
        for e, o in b["objectives"].items():
            g = f[f"Synth/{e}/Model2"]
            stored = g[_pick_run(g, "best")].attrs["chi_sq_final"]
            assert np.isclose(o.chisqr(), stored, rtol=1e-9)
    ext = p.load_best("Model2", [285], h5=p.h5_path, sample="Synth")
    assert ext["source"] == "h5-reconstructed"
    assert np.isclose(ext["objectives"][285.0].chisqr(),
                      b["objectives"][285.0].chisqr(), rtol=1e-6)
    _raises(ProjectError, p.load_best, "Model2", [300])


SLOW = os.environ.get("RSOXR_SLOW") == "1"


def _fake_jaxns(p, model, energy, log_z):
    """Write a cache entry shaped like the worker's (samples near the best fit)."""
    from types import SimpleNamespace
    from Plotting_Refl import save_jaxns
    from gpu_reflect import extract_free_params
    obj = p.load_best(model, [energy])["objectives"][float(energy)]
    pars = extract_free_params(obj)
    rng = np.random.default_rng(0)
    cols = []
    for q in pars:
        lo, hi = q.bounds.lb, q.bounds.ub
        cols.append(np.clip(q.value + 0.01 * (hi - lo) * rng.standard_normal(200), lo, hi))
    smp = np.column_stack(cols)
    med = np.median(smp, axis=0)
    res = SimpleNamespace(samples=smp, log_L_samples=np.zeros(200), log_Z_mean=log_z,
                          log_Z_std=0.3, ESS=150.0, H_mean=5.0, posterior_mean=smp.mean(0),
                          posterior_std=smp.std(0), posterior_median=med,
                          param_names=[q.name for q in pars], run_seconds=0.0)
    path = p.unc_path(model, "jaxns", energy)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_jaxns(path, res)
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump({"method": "jaxns", "model": model, "energy": float(energy),
                   "params": {"normalize": True}, "log_Z_mean": log_z, "log_Z_std": 0.3,
                   "ESS": 150.0, "H_mean": 5.0, "chi2_best": float(obj.chisqr())}, fh)


def test_jaxns_job_cache_and_skip():
    if not SLOW:
        print("  (skipped: set RSOXR_SLOW=1 to run real JAXNS on CPU)")
        return
    import time
    from rsoxr_harness import analysis as A
    p = synthetic()
    _two_fitted_models(p)
    job = _sample(p, "jaxns", "Model1", [285.0], _TINY_JAXNS)
    meta = A.cached_uncertainty(p, "Model1", "jaxns")[285.0]
    assert np.isfinite(meta["log_Z_mean"]) and meta["params"]["normalize"] is True
    assert meta["recipe_hash"] == p.get_model("Model1").physics_hash()
    assert os.path.exists(p.unc_path("Model1", "jaxns", 285.0))
    t0 = time.time()
    job2 = _sample(p, "jaxns", "Model1", [285.0], _TINY_JAXNS)
    assert job2["outputs"]["skipped_cached"] == [285.0] and not job2["outputs"]["energies"]
    r = A.load_uncertainty(p, "Model1", "jaxns")[285.0]
    assert r.samples.shape[1] == len(meta["param_names"])


def test_nuts_job():
    from rsoxr_harness import analysis as A
    p = synthetic()
    _two_fitted_models(p)
    _sample(p, "nuts", "Model1", [285.0], _TINY_NUTS)
    meta = A.cached_uncertainty(p, "Model1", "nuts")[285.0]
    assert np.isfinite(meta["rhat_max"]) and meta["total_samples"] >= 50
    t = A.posterior_table(p, ["Model1"], "nuts")
    row = t[t.param == "Film - thick"].iloc[0]
    assert row.lo <= row["median"] <= row.hi


def test_uncertainty_plots_and_evidence():
    from rsoxr_harness import plots as P, analysis as A
    p = synthetic()
    _two_fitted_models(p)
    for m, lz in (("Model1", -20.0), ("Model2", -18.5)):
        if 285.0 not in A.cached_uncertainty(p, m, "jaxns"):
            if SLOW:
                _sample(p, "jaxns", m, [285.0], _TINY_JAXNS)
            else:
                _fake_jaxns(p, m, 285.0, lz)
    s = A.sum_log_evidence(p, ["Model1", "Model2"])
    assert list(s["n_energies"]) == [1, 1] and s["delta_vs_best"].max() == 0
    if not SLOW:
        assert s.index[0] == "Model2" and np.isclose(s.loc["Model1", "delta_vs_best"], -1.5)
    _png_ok(P.plot_uncertainty(p, "Model1", "jaxns", n_curves=30))
    _png_ok(P.plot_posterior_vs_energy(p, ["Model1", "Model2"], "jaxns",
                                       layer="Film", references=["Film"]))
    _png_ok(P.plot_posterior_vs_energy(p, ["Model1"], "jaxns", param="Film - thick"))
    _png_ok(P.plot_evidence(p, ["Model1", "Model2"]))
    _png_ok(P.plot_corner(p, "Model1", "jaxns", 285))
    if A.cached_uncertainty(p, "Model1", "nuts"):
        _png_ok(P.plot_uncertainty(p, "Model1", "nuts", n_curves=30))
    _raises(KeyError, P.plot_uncertainty, p, "Model2", "nuts")
    from rsoxr_harness.__main__ import main
    assert main(["unc", "-p", p.path, "--models", "Model1", "Model2"]) == 0


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# energy scans (escan.py)
# ---------------------------------------------------------------------------

def _write_escan(p, theta=4.0):
    """Simulate a fixed-angle energy scan of the true synthetic structure."""
    from refnx.reflect import reflectivity
    from rsoxr_harness.testing import TRUE, _film_table
    from rsoxr_harness.materials import resolve
    E = np.arange(276.0, 294.01, 0.5)
    film = _film_table(E)
    sio2 = resolve(p.material("SiO2"), E, p.path)
    si = resolve(p.material("Si"), E, p.path)
    R = []
    for e in E:
        q = np.array([4 * np.pi * np.sin(np.radians(theta)) / (12398.42 / e)])
        f = lambda t: (np.interp(e, t[:, 0], t[:, 1]), np.interp(e, t[:, 0], t[:, 2]))
        w = np.array([[0, 0, 0, 0], [TRUE["Film"][0], *f(film), TRUE["Film"][1]],
                      [TRUE["SiO2"][0], *f(sio2), TRUE["SiO2"][1]], [0, *f(si), 4.0]])
        R.append(reflectivity(q, w, dq=1.0, threads=1)[0])
    path = os.path.join(p.path, f"Synth_Escan_th{theta:g}.dat")
    with open(path, "w") as fh:
        fh.write(f"# synthetic energy scan\n# theta = {theta} deg, two_theta = {2 * theta} deg\n")
        fh.write("Energy(eV)\tR\tError\n")
        for e, r in zip(E, R):
            fh.write(f"{e}\t{r}\t{0.01 * r}\n")
    return path


def test_escan_fit():
    """Energy-scan fits: spec validation, KK map = identity at the data, both modes
    improve on their start, outputs/plots/CLI, restart from the previous result."""
    from rsoxr_harness import escan as X
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    scan = _write_escan(p)
    E, R, th = X.read_scan(scan)
    assert th == 4.0 and E.size == 37 and np.all(R > 0)
    _raises(Exception, p.add_escan, name="bad", model="Model1", scans=[scan],
            kk=[{"layer": "Nope", "formula": "C8H8", "density": 1.05}])
    _raises(ValueError, X.EscanSpec, name="x", model="Model1", scans=[scan], kk=[])
    logs, costs = [], {}
    for name, angle in (("only", False), ("co", True)):
        p.add_escan(name=name, model="Model1", scans=[scan], angle=angle, max_nfev=25,
                    kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}],
                    min_theta=0.3, high_theta=3.0, high_sigma="auto")
        s = X.run(p, name, start="model", workers=4, log=logs.append)
        assert np.isfinite(s["cost"]) and s["nfev"] > 1, s
        start_cost = float([l for l in logs if "start cost" in l][-1].split("start cost ")[1].split()[0])
        assert s["cost"] < start_cost, (s["cost"], start_cost)
        costs[name] = s["cost"]
        r = X.load_result(p, name)
        di = r["data_idx"]
        assert r["E_grid"][0] < E[0] and r["E_grid"][-1] > E[-1]            # window extends past the data
        assert np.allclose(r["E_grid"][di], E, atol=0.06)
        resp = np.load(s["kk_response"]["Film"])
        assert np.abs(resp["N"][1:-1, 1:-1] - np.eye(resp["N"].shape[0] - 2)).max() < 1e-6
        d = X.escan_dir(p, name)
        for f in ("result.npz", "summary.json", "paths_Film.csv"):
            assert os.path.exists(os.path.join(d, f)), f
        if angle:
            assert "cost_angle" in s and "scale" in s["params"] and "thick:Film" in s["params"]
        else:
            assert "scale" not in s["params"]                               # geometry fixed
        for f in X.plot(p, name):
            _png_ok(f)
    # restart from the previous result: starts at (about) the last cost
    s2 = X.run(p, "only", start="last", max_nfev=5, workers=4, log=logs.append)
    last_start = [l for l in logs if "start cost" in l][-1]
    assert "start: previous result" in last_start
    assert s2["cost"] <= costs["only"] * 1.001 + 1e-6, (s2["cost"], costs["only"])
    assert os.path.exists(os.path.join(X.escan_dir(p, "only"), "result_prev.npz"))
    assert main(["escan", "list", "-p", p.path]) == 0
    assert main(["escan", "show", "only", "co", "-p", p.path]) == 0


def test_escan_free_scan_scale():
    """scan_scales: a scan written ×0.8 gets its own fitted scale ≈ 0.8; others stay at 1."""
    from rsoxr_harness import escan as X
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    s4 = _write_escan(p, 4.0)
    s3 = _write_escan(p, 3.0)
    low = s3.replace(".dat", "_x0.8.dat")
    with open(s3) as fh, open(low, "w") as out:
        for line in fh:
            parts = line.split("\t")
            try:
                out.write(f"{parts[0]}\t{0.8 * float(parts[1])}\t{0.8 * float(parts[2])}")
            except (ValueError, IndexError):
                out.write(line)
    _raises(ValueError, X.EscanSpec, name="x", model="Model1", scans=[s4, low], scan_scales=[True],
            kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}])
    p.add_escan(name="sc", model="Model1", scans=[s4, low], scan_scales=[False, True], angle=False,
                max_nfev=40, kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}], overwrite=True)
    assert "own fitted scale" in p.get_escan("sc").describe()
    s = X.run(p, "sc", start="model", workers=4, log=lambda *_: None)
    assert "escale:1" in s["params"] and "escale:0" not in s["params"], s["params"]
    # geometry is fixed at a short synthetic fit and the KK offset trades off with
    # the scale, so only ask for the right neighbourhood and a clear cost gain
    assert abs(s["params"]["escale:1"] - 0.8) < 0.08, s["params"]
    p.add_escan(name="sc_fixed", model="Model1", scans=[s4, low], angle=False, max_nfev=40,
                kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}], overwrite=True)
    s_fixed = X.run(p, "sc_fixed", start="model", workers=4, log=lambda *_: None)
    assert s["cost"] < 0.8 * s_fixed["cost"], (s["cost"], s_fixed["cost"])
    for f in X.plot(p, "sc"):
        _png_ok(f)


def test_multiedge_stoich():
    """Multi-edge (C + O) stoichiometry: spec validation and ties, edge sources
    (file, Model:Layer, dir::Model:Layer, spread σ), recovery of a synthetic
    formula/density from two edges, stoich-chi2-format outputs, CLI."""
    from rsoxr_harness import multiedge as ME
    from rsoxr_harness.stoich import load_chi2
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    # synthetic edge tables of C8O2H8 at 1.2 g/cc (bare-atom Im, Re from the same absolute KK)
    true_f, true_rho = "C8O2H8", 1.2
    Ec, Eo = np.arange(280.0, 300.01, 1.0), np.arange(525.0, 550.01, 1.0)
    tabs = [np.column_stack([E, np.zeros_like(E), ME.bare_imag(true_f, true_rho, E)]) for E in (Ec, Eo)]
    Ekk, re_kk, _ = ME.abs_kk(true_f, true_rho, [np.column_stack([t, np.full((len(t), 2), 0.1)]) for t in tabs])
    paths = []
    for lab, t in zip(("C", "O"), tabs):
        t[:, 1] = np.interp(t[:, 0], Ekk, re_kk)
        f = os.path.join(p.path, f"synth_{lab}.csv")
        np.savetxt(f, np.column_stack([t, np.full((len(t), 2), 0.05)]), delimiter=",",
                   header="E,Re,Im,sRe,sIm", comments="")
        paths.append(f)
    edges = [{"label": "C", "source": paths[0], "sigma": "columns"},
             {"label": "O", "source": paths[1], "sigma": "columns"}]
    # validation + ties
    _raises(ValueError, ME.MultiEdgeSpec, name="x", edges=[], atoms=["C"], counts=[8])
    _raises(ValueError, ME.MultiEdgeSpec, name="x", edges=edges, atoms=["C", "O"], counts=[8])
    _raises(ValueError, ME.MultiEdgeSpec, name="x", edges=edges + [dict(edges[0])], atoms=["C"], counts=[8])
    _raises(ValueError, ME.MultiEdgeSpec, name="x", edges=edges, atoms=["C", "H"], counts=[8, 0],
            ties={"H": ["N", 1.0]})
    sp = ME.MultiEdgeSpec(name="x", edges=edges, atoms=["C", "O", "H"], counts=[[4, 8, 4], [1, 2], 0],
                          ties={"H": ["C", 1.0]})
    assert sp.candidates() == ["C4O1H4", "C4O2H4", "C8O1H8", "C8O2H8"], sp.candidates()
    # Model:Layer / dir::Model:Layer / spread σ sources resolve to [E, Re, Im, σRe, σIm]
    for src in ("Model1:Film", f"{p.path}::Model1:Film"):
        t, prov = ME.edge_table(p, {"label": "F", "source": src, "sigma": "spread:Model1"})
        assert t.shape[1] == 5 and np.allclose(t[:, 3:], np.sqrt(0.05 ** 2 + (0.03 * np.abs(t[:, 1:3])) ** 2))
    _raises(Exception, p.add_multiedge, name="bad", edges=[{"label": "F", "source": "Model1:Nope", "sigma": 0.1}],
            atoms=["C"], counts=[8])
    # recovery: true formula and density, both scorings, chi2-format outputs
    p.add_multiedge(name="me", edges=edges, atoms=["C", "O", "H"], counts=[8, [1, 4], 0],
                    ties={"H": ["C", 1.0]}, step_points=[280, 282, 548, 550], density_range=(0.8, 1.6),
                    scoring="both", overwrite=True)
    out = ME.run(p, "me", workers=2, verbose=False)
    df, info, _ = out["twoedge"]
    assert df.formula.iloc[0] == true_f and abs(info["best_density"] - true_rho) < 0.02, (df.head(), info)
    assert out["stepedge"][0].formula.iloc[0] == true_f
    for nm in ("me", "me_stepedge"):
        d2, i2, g2 = load_chi2(p.stoich_dir(nm))
        assert len(d2) == 4 and g2["chi2"].shape == (4, 401) and i2["nu"] >= 1
    for f in ("spec.json", "edge_C.csv", "edge_O.csv"):
        assert os.path.exists(os.path.join(p.stoich_dir("me"), f)), f
    s = ME.summary(p, "me")
    assert s["best"] == true_f and "O" not in s["at_grid_edge"], s
    # grid-edge flag: truth (O2) outside a grid of O3..O4
    p.add_multiedge(name="me_edge", edges=edges, atoms=["C", "O", "H"], counts=[8, [3, 4], 0],
                    ties={"H": ["C", 1.0]}, density_range=(0.8, 1.6), overwrite=True)
    ME.run(p, "me_edge", workers=2, verbose=False)
    assert "O" in ME.summary(p, "me_edge")["at_grid_edge"]
    # CLI
    assert main(["multiedge", "add", "me_cli", "-p", p.path, "--edge", "C", paths[0], "columns",
                 "--edge", "O", paths[1], "0.1", "525", "540", "--atoms", "C", "O", "H",
                 "--counts", "8", "1:2", "0", "--tie", "H:C:1", "--density", "0.8", "1.6",
                 "--overwrite"]) == 0
    sp = p.__class__.open(p.path).get_multiedge("me_cli")
    assert sp.edges[1]["erange"] == [525.0, 540.0] and sp.edges[1]["sigma"] == 0.1
    assert main(["multiedge", "list", "-p", p.path]) == 0
    assert main(["multiedge", "show", "me", "me_cli", "-p", p.path]) == 0


def test_escan_isld_bases():
    """isld_basis bspline / nexafs: basis algebra, spec validation, both fit modes run,
    improve on their start, restart from their own coefficients, outputs + CLI."""
    from rsoxr_harness import escan as X
    from rsoxr_harness import nexafs as NX
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    scan = _write_escan(p)
    # B-spline basis: partition of unity, clamped ends, prior blind to straight lines
    E = np.linspace(250.0, 330.0, 161)
    br = X.bspline_knots(250, 330, 270, 300, 0.5, 2.0, [[284, 290, 0.25]])
    assert br[0] == 250 and br[-1] == 330 and np.all(np.diff(br) > 0)
    assert np.allclose(np.diff(br[(br > 284.3) & (br < 289.7)]), 0.25, atol=1e-6)
    sig = lambda x: np.full(np.size(x), 0.05)
    B, L, t = X.bspline_basis(E, br, sig)
    assert np.allclose(B.sum(1), 1) and B[0, 0] == 1 and B[-1, -1] == 1
    grev = np.array([t[k + 1:k + 4].mean() for k in range(B.shape[1])])     # Greville: linear reproduction
    assert np.allclose(B @ (2 + 0.01 * grev), 2 + 0.01 * E, atol=1e-9)
    assert np.abs(L @ (2 + 0.01 * grev)).max() < 1e-6 * np.abs(L).max()
    assert np.linalg.norm(L @ np.sin(grev / 3)) > 1.0
    # spec validation
    _raises(ValueError, X.EscanSpec, name="x", model="Model1", scans=[scan], isld_basis="spline",
            kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}])
    _raises(ValueError, X.EscanSpec, name="x", model="Model1", scans=[scan], isld_basis="nexafs",
            kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}])
    _raises(Exception, p.add_escan, name="x", model="Model1", scans=[scan], isld_basis="nexafs",
            kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}],
            nexafs=[{"layer": "Film", "fit": "no_such_fit"}])
    # NEXAFS start models: a stored model (8 free) and a fit of a 2-free copy to the
    # seed model's Film isld (the synthetic Model1 has only 3 energies)
    pk = [NX.peak("p1", (285.5, 284.5, 286.5), (1.0, 0.3, 3.0), (1.0, 0.0, 5.0))]
    m = NX.make_model("film_pk", pk, [NX.edge((288.0, 287.0, 289.0), (2.0, 0.0, 8.0), (0.8, 0.3, 3.0),
                                               (0.01, 0.0, 0.1))], baseline=(1.0, 0.0, 3.0))
    NX.save_model(p, m, overwrite=True)
    m2 = NX.make_model("film_pk2", [NX.peak("p1", 285.5, 1.0, 1.0)],
                       [NX.edge(288.0, (2.0, 0.0, 8.0), 0.8, 0.01)], baseline=(1.0, 0.0, 3.0))
    NX.save_model(p, m2, overwrite=True)
    NX.run_fit(p, "film_pk2", "Model1:Film", name="film_pk_fit", signal="isld")
    logs = []
    kk = [{"layer": "Film", "formula": "C8H8", "density": 1.05}]
    cases = (("bs_only", False, dict(isld_basis="bspline", knot_step=1.0, knot_dense=[[283, 290, 0.5]])),
             ("bs_co", True, dict(isld_basis="bspline", knot_step=1.0)),
             ("nx_only", False, dict(isld_basis="nexafs", nexafs=[{"layer": "Film", "fit": "film_pk_fit"}])),
             ("nx_co", True, dict(isld_basis="nexafs", nexafs=[{"layer": "Film", "model": "film_pk"}])))
    for nm, angle, kw in cases:
        name = nm[:2]
        p.add_escan(name=nm, model="Model1", scans=[scan], angle=angle, max_nfev=20, kk=kk,
                    min_theta=0.3, overwrite=True, **kw)
        assert kw["isld_basis"] in p.get_escan(nm).describe()
        s = X.run(p, nm, start="model", workers=4, log=logs.append)
        start_cost = float([l for l in logs if "start cost" in l][-1].split("start cost ")[1].split()[0])
        assert np.isfinite(s["cost"]) and s["cost"] < start_cost, (nm, s["cost"], start_cost)
        assert s["isld_basis"] == kw["isld_basis"]
        r = X.load_result(p, nm)
        assert str(r["basis_Film"]) == kw["isld_basis"]
        assert np.all(np.isfinite(r["isld_Film"])) and np.all(np.isfinite(r["sld_Film"]))
        if name == "nx":
            assert "nexafs" in s and os.path.exists(s["nexafs"]["Film"]["model_json"])
            assert s["basis_params"]["Film"] == (2 if nm == "nx_only" else 8)
        else:
            assert "knots_Film" in r
        for f in X.plot(p, nm):
            _png_ok(f)
        if not angle:
            # restart from its own coefficients reproduces (about) the last cost
            s2 = X.run(p, nm, start="last", max_nfev=3, workers=4, log=logs.append)
            assert s2["cost"] <= s["cost"] * 1.001 + 1e-6, (nm, s2["cost"], s["cost"])
    assert main(["escan", "add", "cli_bs", "-p", p.path, "--model", "Model1", "--scans", scan,
                 "--kk", "Film:C8H8:1.05", "--isld-basis", "bspline", "--knot-step", "1",
                 "--knot-dense", "283:290:0.5", "--overwrite"]) == 0
    assert p.__class__.open(p.path).get_escan("cli_bs").knot_dense == [[283.0, 290.0, 0.5]]
    assert main(["escan", "add", "cli_nx", "-p", p.path, "--model", "Model1", "--scans", scan,
                 "--kk", "Film:C8H8:1.05", "--isld-basis", "nexafs", "--nexafs-fit", "Film:film_pk_fit:0.2",
                 "--overwrite"]) == 0
    sp = p.__class__.open(p.path).get_escan("cli_nx")
    assert sp.nexafs == [{"layer": "Film", "fit": "film_pk_fit", "shift": 0.2}]


# ---------------------------------------------------------------------------
# NEXAFS peak fitting
# ---------------------------------------------------------------------------
_NB_PEAKS = {   # INT_MOX notebook format (subset of peak_params_AsDep16mj_Carbon)
    "peak_1_energy": 285.6, "peak_1_energy_bounds": (285.4, 285.6, False), "peak_1_width": 1.0,
    "peak_1_width_bounds": (0.4, 1, True), "peak_1_height": 0.2, "peak_1_height_bounds": (0.1, 1, True),
    "peak_1_color": "#0070C0",
    "peak_2_energy": 287.2, "peak_2_energy_bounds": (287, 287.3, True), "peak_2_width": 0.8,
    "peak_2_width_bounds": (0.3, 0.8, True), "peak_2_height": 0.4, "peak_2_height_bounds": (0.1, 1.3, True),
    "peak_3_energy": 292.8, "peak_3_energy_bounds": (292.7, 293, True), "peak_3_width": 3.9,
    "peak_3_width_bounds": (3.2, 5, True), "peak_3_height": 0.2, "peak_3_height_bounds": (0.1, 0.8, True),
}
_NB_EDGE = {"location": 289.5, "height": 1.0, "width": 0.8, "decay": 0.006}


def test_nexafs_model_ops_and_notebook_import():
    from rsoxr_harness import nexafs as N
    m = N.from_notebook_dicts("nb", _NB_PEAKS, _NB_EDGE, baseline=0.1)
    assert [p["name"] for p in m["peaks"]] == ["p1", "p2", "p3"]
    assert not m["peaks"][0]["energy"]["vary"] and m["peaks"][0]["width"]["vary"]
    assert m["edges"][0]["location"]["vary"] is False          # no bounds → fixed
    assert N.free_keys(m) == ["p1.width", "p1.height", "p2.energy", "p2.width", "p2.height",
                              "p3.energy", "p3.width", "p3.height"]
    m2 = N.apply_ops(m, [
        {"op": "add_peak", "energy": (288.5, 288.2, 288.8), "width": (1, 0.5, 2), "height": (0.5, 0, 2)},
        {"op": "remove_peak", "name": "p3"},
        {"op": "freeze", "params": ["energy", "width"]},
        {"op": "window", "param": "location", "pm": 0.5, "peaks": [], "edges": True},
        {"op": "shift_energies", "delta": -1.0},
        {"op": "scale_heights", "factor": 4.0},
    ])
    names = [p["name"] for p in m2["peaks"]]
    assert names == ["p1", "p2", "p4"], names                  # new peak got the next free name
    assert all(not p["energy"]["vary"] and not p["width"]["vary"] for p in m2["peaks"])
    loc = m2["edges"][0]["location"]
    assert loc["vary"] and abs(loc["value"] - 288.5) < 1e-9 and abs(loc["lo"] - 288.0) < 1e-9
    assert abs(m2["peaks"][1]["height"]["value"] - 1.6) < 1e-9
    assert abs(m2["peaks"][1]["height"]["hi"] - 5.2) < 1e-9
    _raises(KeyError, N.apply_ops, m, [{"op": "remove_peak", "name": "nope"}])
    _raises(ValueError, N.apply_ops, m, [{"op": "set_peak", "name": "p2", "energy": (300, 287, 288)}])
    p = synthetic()
    N.save_model(p, m)
    N.derive_peak_model(p, "nb", "nb2", [{"op": "freeze", "params": "height"}], description="d")
    p = FitProject.open(p.path)                                # persisted in project.json
    assert {"nb", "nb2"} <= set(N.model_names(p)) and N.get_model(p, "nb2")["parent"] == "nb"
    _raises(ValueError, N.save_model, p, dict(N.get_model(p, "nb"), description="changed"))
    assert "p2" in N.model_table(N.get_model(p, "nb"))


def test_nexafs_fit_recovers_synthetic():
    """Model = reference NEXAFS_BuildingBlock forward model; a perturbed start
    recovers the truth; isld/µ files, frozen-shape transfer, series, plots."""
    from rsoxr_harness import nexafs as N
    from rsoxr_harness import plots as P
    from NEXAFS_BuildingBlock import simulate_nexafs_spectrum_for_fitting
    p = synthetic()
    truth = N.make_model("truth", [
        N.peak("pi", 285.3, 0.6, 6.0), N.peak("co", 288.4, 0.9, 3.0),
        N.peak("sig", 294.0, 5.0, 2.5)], [N.edge(289.8, 4.0, 0.8, 0.01)], baseline=0.4)
    E = np.arange(278.0, 320.0, 0.1)
    y = N.evaluate(truth, E)
    nb = {}
    for i, pk in enumerate(truth["peaks"], 1):
        nb.update({f"peak_{i}_energy": pk["energy"]["value"], f"peak_{i}_width": pk["width"]["value"],
                   f"peak_{i}_height": pk["height"]["value"]})
    ref = simulate_nexafs_spectrum_for_fitting(E, nb, {k: truth["edges"][0][k]["value"]
                                                       for k in N.EDGE_PARAMS}, 0.4)
    assert np.allclose(y, ref), "forward model differs from NEXAFS_BuildingBlock"
    rng = np.random.default_rng(1)
    noisy = y + rng.normal(0, 0.02, len(E))
    d = os.path.join(p.path, "nexafs_test")
    os.makedirs(d, exist_ok=True)
    f3 = os.path.join(d, "sld.csv")
    np.savetxt(f3, np.column_stack([E, np.zeros_like(E), noisy]), delimiter=",",
               header="E,Re,Im", comments="")
    f2 = os.path.join(d, "spec.dat")
    np.savetxt(f2, np.column_stack([E, noisy]))
    start = N.make_model("start", [
        N.peak("pi", (285.5, 285.0, 286.0), (0.9, 0.3, 2), (4, 0, 15)),
        N.peak("co", (288.2, 287.8, 288.8), (1.2, 0.3, 2), (2, 0, 10)),
        N.peak("sig", (293.0, 291.0, 296.0), (4.0, 2, 8), (2, 0, 6))],
        [N.edge((289.5, 289.0, 290.5), (3, 0, 10), (0.8, 0.3, 2), (0.02, 0, 0.1))],
        baseline=(0.3, 0, 1))
    N.save_model(p, start)
    s = N.run_fit(p, "start", f3, name="syn", n_starts=3)
    assert s["signal"] == "isld" and s["n_points"] == len(E) and s["success"]
    v = s["all_values"]
    for k, t in (("pi.energy", 285.3), ("co.energy", 288.4), ("pi.width", 0.6),
                 ("pi.height", 6.0), ("edge.location", 289.8), ("baseline", 0.4)):
        assert abs(v[k] - t) < 0.05 * max(1, abs(t) / 10), (k, v[k], t)
    assert s["rmse"] < 0.03 and s["r_squared"] > 0.999 and not s["at_bound"]
    pk = {q["name"]: q for q in s["peaks"]}
    assert abs(pk["pi"]["area"] - 6.0 * 0.6 * N.GAUSS_AREA) < 0.1
    # 2-column spectrum + window + shift
    s2 = N.run_fit(p, "start", f2, name="syn2", erange=(280, 300), energy_shift=0.2)
    assert s2["signal"] == "intensity" and abs(s2["all_values"]["pi.energy"] - 285.5) < 0.05
    # isld → µ conversion: µ = 4πβ/λ = 2·isld·1e-6·λ, ×1e4 → µm⁻¹
    dm = N.load_signal(p, f3, signal="mu")
    lam = N.HC / E
    assert np.allclose(dm["y"], noisy * 2e-6 * lam * 1e4)
    _raises(ValueError, N.load_signal, p, f2, signal="mu")
    # sparse transfer: shape frozen from the dense fit, heights only
    N.derive_peak_model(p, "start", "frozen", [{"op": "seed_from_fit", "fit": "syn"},
                                              {"op": "freeze", "params": ["energy", "width"]}])
    sparse = os.path.join(d, "sparse.csv")
    k = np.arange(0, len(E), 15)
    np.savetxt(sparse, np.column_stack([E[k], np.zeros(len(k)), noisy[k]]), delimiter=",")
    s3 = N.run_fit(p, "frozen", sparse, name="syn_sparse")
    assert s3["n_free"] == len(N.free_keys(N.get_model(p, "frozen")))
    t = N.peak_series(p, ["syn", "syn_sparse"], peak="pi")
    assert abs(t.value.iloc[0] - t.value.iloc[1]) < 0.15 * t.value.iloc[0], t
    r = N.peak_series(p, ["syn", "syn_sparse"], ratio=(285.3, 288.4), by="energy")
    assert np.allclose(r.value, 6 * 0.6 / (3 * 0.9), rtol=0.1)
    assert set(N.fit_names(p)) >= {"syn", "syn2", "syn_sparse"}
    assert "AT BOUND" not in N.format_fit(N.load_fit(p, "syn"))
    # suggestion finds the sharp peaks
    sm = N.suggest_model(E, noisy, erange=(280, 320))
    es = [q["energy"]["value"] for q in sm["peaks"]]
    assert any(abs(e - 285.3) < 0.2 for e in es) and any(abs(e - 288.4) < 0.3 for e in es), es
    _png_ok(P.plot_nexafs_fit(p, ["syn", "syn_sparse"]))
    _png_ok(P.plot_nexafs_series(p, ["syn", "syn_sparse"], peak="pi", x=[0, 1]))


def test_nexafs_export_kk_material():
    from rsoxr_harness import nexafs as N
    p = synthetic()
    if "syn" not in N.fit_names(p):
        test_nexafs_fit_recovers_synthetic()
    path, info = N.export_material(p, "syn", "C8H8", 1.05, register_as="NX_syn")
    a = load_table(path)
    assert a.shape[1] == 3 and a[:, 0].min() <= 278.1 and a[:, 0].max() >= 319.8
    assert 0.5 < info["im_scale"] < 2.0, info
    p = FitProject.open(p.path)
    assert "NX_syn" in p.cfg["materials"]
    _raises(ValueError, N.export_material, p, "syn2", "C8H8", 1.05)   # intensity fit


# ---------------------------------------------------------------------------
# Fast (batched, closed-form) stoichiometry search: kk_fast_search
# ---------------------------------------------------------------------------

def _fast_data():
    """KK-self-consistent C8H8 @ 1.05 g/cm3 table (270-330 eV) and its merge window; shared by the fast-search tests."""
    if "fast_tab" not in _TMP:
        d = tempfile.mkdtemp(prefix="rsoxr_fast_")
        _TMP["fast_dir"] = d
        _TMP["fast_tab"] = _stoich_table(os.path.join(d, "t.csv"))
    return _TMP["fast_tab"], [270.0, 330.0]


def _legacy_kw(**kw):
    return dict(n_workers=4, verbose=False, fast=False, **kw)


def _assert_tables_match(leg, fst, rho_tol=2e-4, mse_rtol=1e-9, mse_atol=1e-12):
    """Same candidates; interior optima agree to mse_rtol (+ mse_atol: a KK-consistent test table has MSE ~1e-20 for the
    true formula, pure roundoff); where the optimum sits ON a density bound the closed form is exact while legacy's
    bounded Brent (xatol 1e-4) stops short, so there the fast cost may only be lower."""
    assert list(leg.columns) == list(fst.columns), (list(leg.columns), list(fst.columns))
    L, Fd = leg.set_index("formula"), fst.set_index("formula")
    assert set(L.index) == set(Fd.index) and len(L) == len(leg) == len(fst)
    fin = np.isfinite(L["mse"]).values
    assert (np.isfinite(Fd.loc[L.index, "mse"]).values == fin).all()           # same failures / inf rows
    f, l = Fd.loc[L.index], L
    drho = np.abs(f["density"].values - l["density"].values)[fin]
    assert np.nanmax(drho) < rho_tol, np.nanmax(drho)
    assert (f["mse"].values[fin] <= l["mse"].values[fin] * (1 + 1e-9) + 1e-12).all()        # never worse than legacy
    lo, hi = _bounds_of(fst)
    at_b = (np.abs(f["density"].values - lo) < 1e-9) | (np.abs(f["density"].values - hi) < 1e-9)
    interior = fin & ~at_b
    dm = np.abs(f["mse"].values - l["mse"].values)[interior]
    tol = mse_rtol * l["mse"].values[interior] + mse_atol
    assert dm.size == 0 or (dm <= tol).all(), (dm / tol).max()
    assert np.all(np.diff(fst["mse"].values[np.isfinite(fst["mse"].values)]) >= 0)        # sorted by cost


def _bounds_of(df):
    return df.attrs.get("rho_lo", 0.8), df.attrs.get("rho_hi", 2.5)


def test_fast_search_atoms_matches_legacy():
    import kk_stoichiometry_fit as K
    tab, mp = _fast_data()
    cr = [[0, 4], [0, 4], [0, 2]]
    leg, lb = K.fit_stoichiometry_density(tab, ["C", "H", "O"], cr, (0.8, 2.5), mp, **_legacy_kw())
    fst, fb = K.fit_stoichiometry_density(tab, ["C", "H", "O"], cr, (0.8, 2.5), mp, verbose=False)
    assert fst.attrs["engine"] == "fast-numpy" and fst.attrs["n_candidates_total"] == 75
    _assert_tables_match(leg, fst)
    assert abs(fb["mse"] - lb["mse"]) < 1e-9 * max(1.0, abs(lb["mse"])), (fb, lb)
    # energy_mask: only the residual window changes, the KK transform still uses the whole spectrum
    leg, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 6], [1, 8]], (0.8, 2.5), mp,
                                         energy_mask=[(270, 284), (300, 330)], **_legacy_kw())
    fst, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 6], [1, 8]], (0.8, 2.5), mp,
                                         energy_mask=[(270, 284), (300, 330)], verbose=False)
    assert fst.attrs["engine"] == "fast-numpy"
    _assert_tables_match(leg, fst)


def test_fast_search_fragments_matches_legacy():
    import kk_stoichiometry_fit as K
    tab, mp = _fast_data()
    fr, cr = ["CH2", "C2H4", "O"], [[0, 3], [0, 2], [0, 2]]       # CH2 x2 == C2H4 x1: duplicate formulas, plus the empty tuple
    leg, _ = K.fit_stoichiometry_density_fragments(tab, fr, cr, (0.8, 2.5), mp, **_legacy_kw())
    fst, _ = K.fit_stoichiometry_density_fragments(tab, fr, cr, (0.8, 2.5), mp, verbose=False)
    assert fst.attrs["engine"] == "fast-numpy"
    assert len(leg) < 3 * 2 * 2 * 3 and len(leg) == len(fst)                      # dedupe + zero-skip happened
    _assert_tables_match(leg, fst)
    leg, _ = K.fit_stoichiometry_density_fragments(tab, ["C8H8", "CH2"], [1, [0, 3]], (0.8, 2.5), mp,
                                                   energy_mask=[(270, 290), (300, 330)], **_legacy_kw())
    fst, _ = K.fit_stoichiometry_density_fragments(tab, ["C8H8", "CH2"], [1, [0, 3]], (0.8, 2.5), mp,
                                                   energy_mask=[(270, 290), (300, 330)], verbose=False)
    _assert_tables_match(leg, fst)


def test_fast_species_superposition_property():
    """SLD(rho=1) of a compound == mass-fraction-weighted sum of its species' SLDs, for random formulas/merge windows."""
    import kk_stoichiometry_fit as K
    from kkcalc import data as kd
    tab, _ = _fast_data()
    rng = np.random.default_rng(7)
    for _ in range(12):
        lo, hi = float(rng.uniform(268, 280)), float(rng.uniform(320, 332))
        mask = (max(lo, 270.0), min(hi, 330.0))
        (_, e_fit, R, I, e_beta, _) = K._prepare_fit_data(tab, mask)
        mpt = [lo, hi]
        counts = {"C": int(rng.integers(0, 12)), "H": int(rng.integers(0, 14)), "O": int(rng.integers(0, 4)), "N": int(rng.integers(0, 3))}
        counts = {k: v for k, v in counts.items() if v}
        if not counts:
            continue
        formula = "".join(f"{k}{v}" for k, v in counts.items())
        asf, M = K._asf_output_for_formula(e_beta, formula, mpt, {})
        r, i = K._asf_to_both_sld(asf, M, 1.0, e_fit)
        w = {}
        pr = pi_ = 0.0
        for k, v in counts.items():
            a, m_k = K._asf_output_for_formula(e_beta, k, mpt, {})
            r_k, i_k = K._asf_to_both_sld(a, m_k, 1.0, e_fit)
            pr = pr + v * m_k * r_k; pi_ = pi_ + v * m_k * i_k
        tot = sum(v * kd.calculate_FormulaMass(kd.ParseChemicalFormula(k)) for k, v in counts.items())
        assert np.allclose(M, tot, rtol=1e-12)
        assert np.allclose(r, pr / tot, atol=1e-8, rtol=1e-9), (formula, np.abs(r - pr / tot).max())
        assert np.allclose(i, pi_ / tot, atol=1e-8, rtol=1e-9), (formula, np.abs(i - pi_ / tot).max())


def test_fast_density_bounds_clip():
    import kk_stoichiometry_fit as K
    tab, mp = _fast_data()
    for rng_ in ((0.8, 0.9), (1.5, 2.0)):                    # true optimum is 1.05: above the upper / below the lower bound
        leg, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [8, [4, 8, 4]], rng_, mp, **_legacy_kw())
        fst, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [8, [4, 8, 4]], rng_, mp, verbose=False)
        d = fst["density"].values
        assert np.all((np.abs(d - rng_[0]) < 1e-12) | (np.abs(d - rng_[1]) < 1e-12)), d      # exactly on a bound
        assert np.all(np.abs(d - leg.set_index("formula").loc[fst["formula"], "density"].values) < 2e-4)
        assert np.all(fst["mse"].values <= leg.set_index("formula").loc[fst["formula"], "mse"].values * (1 + 1e-12))


def test_fast_search_edge_cases():
    import warnings
    import kk_stoichiometry_fit as K
    tab, mp = _fast_data()
    # zero counts and the all-zero candidate (legacy: inf; same here, density NaN)
    leg, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[0, 2], [0, 2]], (0.8, 2.5), mp, **_legacy_kw())
    fst, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[0, 2], [0, 2]], (0.8, 2.5), mp, verbose=False)
    assert fst.attrs["engine"] == "fast-numpy"
    z = fst[(fst.n_C == 0) & (fst.n_H == 0)].iloc[0]
    assert not np.isfinite(z["mse"]) and not np.isfinite(leg[(leg.n_C == 0) & (leg.n_H == 0)].iloc[0]["mse"])
    assert np.array_equal(np.isfinite(leg.set_index("formula").loc[fst.formula, "mse"].values), np.isfinite(fst.mse.values))
    # NaN points in the residual data (real SLD) are ignored per array, as K._mse does.  (A NaN in the IMAGINARY column is the
    # KK input and poisons the transform for every candidate: the fast path then warns and the legacy search reports inf.)
    bad = tab.copy(); bad[5, 1] = np.nan; bad[20, 1] = np.nan
    leg, _ = K.fit_stoichiometry_density(bad, ["C", "H"], [8, [4, 12, 4]], (0.8, 2.5), mp, **_legacy_kw())
    fst, _ = K.fit_stoichiometry_density(bad, ["C", "H"], [8, [4, 12, 4]], (0.8, 2.5), mp, verbose=False)
    assert fst.attrs["engine"] == "fast-numpy"
    _assert_tables_match(leg, fst)
    # conditions outside the fast path's validity silently use the legacy search (no engine attribute, no warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        a, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [8, [6, 10, 2]], (0.8, 2.5), [280.0, 320.0], n_workers=2, verbose=False)
        b, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [8, [6, 10, 2]], (0.8, 2.5), mp, n_workers=2, verbose=False,
                                           kk_kwargs={"fix_distortions": True})
        c, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [8, [6, 10, 2]], (0.8, 2.5), mp, n_workers=2, verbose=False,
                                           optimise_density=False, n_density_grid=20)
    assert "engine" not in a.attrs and "engine" not in b.attrs and "engine" not in c.attrs
    # a species whose KK transform fails -> warning + the legacy table
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fst, _ = K.fit_stoichiometry_density(tab, ["C", "Xx"], [[1, 2], [0, 1]], (0.8, 2.5), mp, n_workers=2, verbose=False)
    assert any("falling back" in str(x.message) for x in w), [str(x.message) for x in w]
    leg, _ = K.fit_stoichiometry_density(tab, ["C", "Xx"], [[1, 2], [0, 1]], (0.8, 2.5), mp, **_legacy_kw())
    assert "engine" not in fst.attrs
    assert np.array_equal(np.isfinite(leg.set_index("formula").loc[fst.formula, "mse"].values), np.isfinite(fst.mse.values))


def test_fast_search_fallback_switches():
    import warnings
    import kk_stoichiometry_fit as K
    import kk_fast_search as F
    tab, mp = _fast_data()
    args = (tab, ["C", "H"], [8, [6, 10, 2]], (0.8, 2.5), mp)
    ref, _ = K.fit_stoichiometry_density(*args, **_legacy_kw())
    orig = F.species_statistics
    try:
        # any unexpected failure of the fast path: warning + the legacy result
        def boom(*a, **k):
            raise RuntimeError("synthetic failure")
        F.species_statistics = boom
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            got, _ = K.fit_stoichiometry_density(*args, n_workers=2, verbose=False)
        assert any("falling back" in str(x.message) for x in w) and "engine" not in got.attrs
        assert np.allclose(got.sort_values("formula").mse.values, ref.sort_values("formula").mse.values, rtol=1e-12)
        # REFLTOOLS_KK_FAST=0 disables it (the fast code is never called); fast=True overrides the variable
        def never(*a, **k):
            raise AssertionError("fast path was called")
        F.species_statistics = never
        os.environ["REFLTOOLS_KK_FAST"] = "0"
        got, _ = K.fit_stoichiometry_density(*args, n_workers=2, verbose=False)
        assert "engine" not in got.attrs
        assert F.fast_enabled() is False and F.fast_enabled(True) is True
    finally:
        os.environ.pop("REFLTOOLS_KK_FAST", None)
        F.species_statistics = orig
    # the module not being importable at all -> legacy, no error
    saved = sys.modules.get("kk_fast_search")
    sys.modules["kk_fast_search"] = None
    try:
        got, _ = K.fit_stoichiometry_density(*args, n_workers=2, verbose=False)
        assert "engine" not in got.attrs and len(got) == len(ref)
    finally:
        sys.modules["kk_fast_search"] = saved
    # stock kkcalc (no KK_PP_legacy): the search still works and kk_info() says so
    from kkcalc import kk
    legacy_fn = getattr(kk, "KK_PP_legacy", None)
    if legacy_fn is not None:
        del kk.KK_PP_legacy
    try:
        info = K.kk_info()
        assert info["fork"] is False and info["backend"] == "stock", info
        got, _ = K.fit_stoichiometry_density(*args, verbose=False)
        assert got.attrs["engine"] == "fast-numpy"
    finally:
        if legacy_fn is not None:
            kk.KK_PP_legacy = legacy_fn
    assert "kkcalc" in K.kk_info_str()


def test_fast_search_dedupe_and_topk():
    import kk_stoichiometry_fit as K
    import kk_fast_search as F
    tab, mp = _fast_data()
    full, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 16], [1, 16]], (0.8, 2.5), mp, verbose=False)
    dd, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 16], [1, 16]], (0.8, 2.5), mp, verbose=False, dedupe=True)
    assert len(dd) < len(full) and "multiplicity" in dd.columns and "multiplicity" not in full.columns
    # chi2_scan counts the free parameters as the results columns starting with "n_": no extra column may match
    assert [c for c in dd.columns if c.startswith("n_")] == ["n_C", "n_H"], list(dd.columns)
    red = [tuple(np.array([r.n_C, r.n_H]) // np.gcd(r.n_C, r.n_H)) for r in dd.itertuples()]
    assert len(set(red)) == len(red)                                        # one row per composition
    r = dd[(dd.n_C == 1) & (dd.n_H == 1)].iloc[0]
    assert r.multiplicity == 16 and r.formula == "C1H1"                     # smallest multiple represents CH
    fi = full.set_index("formula")
    assert np.allclose(dd.mse.values, fi.loc[dd.formula, "mse"].values, rtol=1e-12)     # costs unchanged
    # top_k + dedupe returns the best distinct compositions (the legacy top-10 was dominated by multiples of one)
    tk, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 16], [1, 16]], (0.8, 2.5), mp, verbose=False, dedupe=True, top_k=5)
    assert len(tk) == 5 and list(tk.formula) == list(dd.formula.head(5)), (list(tk.formula), list(dd.formula.head(5)))
    tk2, _ = K.fit_stoichiometry_density(tab, ["C", "H"], [[1, 16], [1, 16]], (0.8, 2.5), mp, verbose=False, top_k=5)
    assert len(tk2) == 5 and tk2.attrs["n_candidates_total"] == 256
    # helper: all-zero rows are dropped; the smallest multiple is kept
    keep, mult = F.dedupe_keep_smallest(np.array([[0, 0], [2, 4], [1, 2], [3, 6], [0, 5], [0, 1], [5, 5]]))
    assert keep.tolist() == [2, 5, 6] and mult.tolist() == [3, 2, 1], (keep, mult)


def test_fast_search_jax_backend_cpu():
    """numpy vs jax (CPU, in a subprocess: importing jax kernels enables x64 process-wide)."""
    import subprocess
    tab, _ = _fast_data()
    npy = os.path.join(_TMP["fast_dir"], "tab.npy")
    np.save(npy, tab)
    code = (
        "import sys, warnings, numpy as np; warnings.simplefilter('ignore')\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r})\n"
        "import kk_stoichiometry_fit as K\n"
        f"tab = np.load({npy!r})\n"
        "kw = dict(verbose=False)\n"
        "args = (tab, ['C','H','O'], [[0,4],[0,4],[0,2]], (0.8,2.5), [270.0,330.0])\n"
        "a, _ = K.fit_stoichiometry_density(*args, **kw)\n"
        "b, _ = K.fit_stoichiometry_density(*args, backend='jax-cpu', **kw)\n"
        "assert b.attrs['engine'] == 'fast-jax', b.attrs\n"
        "A, B = a.set_index('formula'), b.set_index('formula'); B = B.loc[A.index]; fin = np.isfinite(A.mse.values)\n"
        "assert np.allclose(A.mse.values[fin], B.mse.values[fin], rtol=1e-9) and np.allclose(A.density.values[fin], B.density.values[fin], atol=1e-9)\n"
        "t, _ = K.fit_stoichiometry_density(*args, backend='jax-cpu', top_k=5, **kw)\n"
        "assert len(t) == 5 and np.allclose(np.sort(t.mse.values), np.sort(a.mse.values)[:5], rtol=1e-9)\n"
        "print('ok')\n")
    env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if "ModuleNotFoundError" in r.stderr and "jax" in r.stderr:
        return                                                              # jax not installed: nothing to test
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-1500:]


def test_fast_count_scans_match_legacy():
    import matplotlib.pyplot as plt
    import kk_stoichiometry_fit as K
    tab, mp = _fast_data()
    a = K.scan_atom_count_surface(tab, ["C", "H"], [8, 8], "C", (2, 12), (0.8, 2.5), mp, ax=plt.figure().gca(), fast=False)
    b = K.scan_atom_count_surface(tab, ["C", "H"], [8, 8], "C", (2, 12), (0.8, 2.5), mp, ax=plt.figure().gca())
    assert np.array_equal(a[0], b[0]) and np.array_equal(np.isnan(a[1]), np.isnan(b[1]))
    assert np.allclose(a[1], b[1], rtol=1e-9, equal_nan=True) and np.allclose(a[2], b[2], atol=2e-4, equal_nan=True)
    a = K.scan_fragment_count_surface(tab, ["CH2", "O"], [3, 1], "CH2", (0, 6), (0.8, 2.5), mp, ax=plt.figure().gca(), fast=False)
    b = K.scan_fragment_count_surface(tab, ["CH2", "O"], [3, 1], "CH2", (0, 6), (0.8, 2.5), mp, ax=plt.figure().gca())
    assert np.array_equal(np.isnan(a[1]), np.isnan(b[1]))                    # same NaN pattern
    assert np.allclose(a[2], b[2], atol=2e-4, equal_nan=True)
    ok = np.isfinite(a[1])
    assert np.all(b[1][ok] <= a[1][ok] * (1 + 1e-9))                         # closed form is never worse (bound cases)
    plt.close("all")


def test_stoich_spec_new_fields_keep_old_specs_valid():
    from rsoxr_harness.stoich import StoichSpec
    old = {"name": "a", "source": "x.csv", "atoms": ["C", "H"], "counts": [8, [4, 12, 2]], "density_range": [0.8, 1.5]}
    sp = StoichSpec.from_json(old)                         # a spec.json written before the fast path existed
    assert sp.fast is None and sp.backend == "numpy" and sp.dedupe is True
    j = sp.to_json()
    assert "fast" not in j and "backend" not in j and "dedupe" not in j        # defaults are not written -> old == new
    sp2 = StoichSpec(name="a", source="x.csv", atoms=["C", "H"], counts=[8, [4, 12, 2]], density_range=(0.8, 1.5),
                     fast=False, backend="jax-gpu", dedupe=False)
    j2 = sp2.to_json()
    assert j2["fast"] is False and j2["backend"] == "jax-gpu" and j2["dedupe"] is False
    assert StoichSpec.from_json(json.loads(json.dumps(j2))).to_json() == j2
    _raises(ValueError, StoichSpec, name="b", source="x", atoms=["C"], counts=[1], backend="cuda")


def test_stoich_harness_engine_fields_and_fallback():
    from rsoxr_harness.__main__ import main
    from rsoxr_harness import stoich as S
    p = synthetic()
    csv = os.path.join(p.path, "ps_true.csv")
    _stoich_table(csv)
    p.add_stoich(name="fastA", source=csv, atoms=["C", "H"], counts=[[2, 16], [2, 16]],
                 density_range=(0.8, 1.5), n_workers=4, overwrite=True)
    assert main(["stoich", "run", "fastA", "-p", p.path]) == 0
    sa = S.load_result(p.stoich_dir("fastA"))[0]
    assert sa["engine"] == "fast-numpy" and sa["dedupe"] is True and sa["table_truncated"] is False, sa
    assert sa["n_candidates"] == 15 * 15 and sa["n_table_rows"] < sa["n_candidates"], sa
    assert sa["kkcalc"]["version"] and "fast_search" in sa["kkcalc"]
    b = S.final_best(sa)
    assert abs(b["density"] - 1.05) < 2e-3 and b["rmse"] < 1e-3, b
    df = S.load_result(p.stoich_dir("fastA"))[2]
    red = {(r.n_C // np.gcd(r.n_C, r.n_H), r.n_H // np.gcd(r.n_C, r.n_H)) for r in df.itertuples()}
    assert len(red) == len(df)                                                  # one row per composition
    # --no-fast: the legacy pool, every candidate listed, same answer
    assert main(["stoich", "run", "fastA", "--no-fast", "--workers", "4", "-p", p.path]) == 0
    sl = S.load_result(p.stoich_dir("fastA"))[0]
    assert sl["engine"] == "legacy" and sl["n_table_rows"] == 15 * 15 and sl["dedupe"] is False, sl
    bl = S.final_best(sl)
    assert abs(bl["density"] - b["density"]) < 2e-3 and bl["rmse"] < 1e-3
    # a spec saved with fast=False uses the pool without any CLI flag
    p.add_stoich(name="legacyB", source=csv, atoms=["C", "H"], counts=[8, [4, 12, 2]], density_range=(0.8, 1.5),
                 fast=False, n_workers=4, overwrite=True)
    assert main(["stoich", "run", "legacyB", "-p", p.path]) == 0
    assert S.load_result(p.stoich_dir("legacyB"))[0]["engine"] == "legacy"


def test_stoich_cli_gpu_picker():
    import subprocess
    from types import SimpleNamespace
    from rsoxr_harness import __main__ as M
    from rsoxr_harness import jobs as J
    proj = SimpleNamespace()
    real_run, real_busy = subprocess.run, J.busy_gpus
    try:
        J.busy_gpus = lambda project: set()
        subprocess.run = lambda *a, **k: SimpleNamespace(stdout="0, 5000, 90\n1, 150, 3\n2, 100, 0\n")
        assert M._pick_free_gpu(proj) == 2                                     # least memory among the idle ones
        J.busy_gpus = lambda project: {2}
        assert M._pick_free_gpu(proj) == 1                                     # skips a GPU another harness job holds
        subprocess.run = lambda *a, **k: SimpleNamespace(stdout="0, 5000, 90\n1, 4000, 10\n")
        assert M._pick_free_gpu(proj) is None                                  # nothing idle
        def broken(*a, **k):
            raise FileNotFoundError("nvidia-smi")
        subprocess.run = broken
        assert M._pick_free_gpu(proj) is None                                  # no nvidia-smi -> CPU
    finally:
        subprocess.run, J.busy_gpus = real_run, real_busy


# ---------------------------------------------------------------------------
# Linear-combination optics layers (rsoxr_harness.optics)
# ---------------------------------------------------------------------------

def _optics_peak_model(p):
    from rsoxr_harness import nexafs as N
    if "pm" not in N.model_names(p):
        N.new_peak_model(p, "pm", [N.peak("p1", 285.5, 1.5, 2.0), N.peak("p2", 287.5, 2.0, 1.0)])


def _optics_recipe(name="O1", shared=True, mix=None, peaks=True, scale=(0.7, 1.3, 1.0)):
    opt = {"scale": scale, "shared": shared}
    if mix:
        opt["mix"] = mix
    if peaks:
        opt["peaks"] = {"model": "pm", "kk": {"formula": "C8H8", "density": 1.05},
                        "height": 0.5, "pos_flex": 0.2, "fwhm_flex": 0.1}
    return R.ModelRecipe(name=name, layers=[
        LayerSpec("air"),
        LayerSpec("Film", "Film", 250, 5, (230, 270, True), (1, 10, True), optics=opt),
        LayerSpec("SiO2", "SiO2", 15, 3, (10, 20, True), (1, 6, True)),
        LayerSpec("Si", "Si", 0, 4, (0, 0, False), (3, 5, False))],
        instrument=R.InstrumentSpec(scale=1.0, bkg=1e-6, vary_bkg=False, dq=1.0,
                                    scale_bounds=(0.5, 2.0)))


def test_lm_bounded_least_squares():
    """On-device bounded LM: agrees with scipy trf (free fit and an active bound), pinned parameters stay put, vmaps over
    starts, and lm_fit / hoisted give the same result with the problem arrays passed as arguments."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import least_squares
    from rsoxr_harness.lm import make_lm, lm_fit, hoisted
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    tt = np.linspace(0, 4, 60)
    yy = 2.0 * np.exp(-0.7 * tt) + 1.0 * np.exp(-3.0 * tt) + 0.01 * rng.standard_normal(tt.size)
    tj, yj = jnp.asarray(tt), jnp.asarray(yy)
    res = lambda q: q[0] * jnp.exp(-q[1] * tj) + q[2] * jnp.exp(-q[3] * tj) - yj
    jac = jax.jacfwd(res)
    solve = jax.jit(make_lm(res, jac))
    lb, ub = jnp.zeros(4), jnp.array([5.0, 5.0, 5.0, 10.0])
    x0 = jnp.array([1.0, 1.0, 2.0, 1.5])
    allfree = jnp.ones(4, bool)
    for ub_ in (ub, jnp.array([1.5, 5.0, 5.0, 10.0])):                     # free optimum, then p0 pinned on its bound
        x, cost, nfev, status, njev = solve(x0, lb, ub_, allfree, 300)
        r = least_squares(lambda q: np.asarray(res(jnp.asarray(q))), np.asarray(x0), jac=lambda q: np.asarray(jac(jnp.asarray(q))),
                          bounds=(np.zeros(4), np.asarray(ub_)), x_scale="jac", method="trf")
        assert status > 0 and np.isclose(float(cost), r.cost, rtol=1e-6), (float(cost), r.cost, int(status))
        assert np.allclose(np.asarray(x), r.x, atol=1e-4)
    assert np.isclose(float(solve(x0, lb, jnp.array([1.5, 5.0, 5.0, 10.0]), allfree, 300)[0][0]), 1.5)
    xp = solve(x0, lb, ub, jnp.array([True, True, True, False]), 300)[0]
    assert float(xp[3]) == 1.5                                              # pinned parameter did not move
    starts = jnp.array([[1.0, 1.0, 2.0, 1.5], [3.0, 0.2, 0.5, 6.0], [0.5, 2.0, 0.5, 0.5]])
    cs = jax.jit(jax.vmap(lambda s0: solve(s0, lb, ub, allfree, 300)))(starts)[1]
    assert np.allclose(np.asarray(cs), float(cs[0]), rtol=1e-6)             # every start reaches the same minimum
    # arrays closed over by the residual are hoisted into arguments; same answer
    xh, ch, nh, sh, _, _ = lm_fit(res, np.asarray(x0), np.asarray(lb), np.asarray(ub), np.ones(4, bool), 300)
    assert sh > 0 and np.isclose(ch, float(solve(x0, lb, ub, allfree, 300)[1]), rtol=1e-8)
    out = hoisted(lambda q: {"r": res(q), "s": jnp.sum(q)}, x0)
    assert np.allclose(np.asarray(out["r"]), np.asarray(res(x0))) and np.isclose(float(out["s"]), 5.5)


def test_lm_chain_rule_jacobian():
    """lm_fit(stages=(G, R, direct)): Jacobian = (coloured ∂R/∂g)·(∂G/∂x) + direct part equals the dense one, on a toy
    (G = dense linear map, R = local interpolation-like residuals + direct scale) and on a real escan Problem; the chain
    fit reaches the dense-Jacobian fit's cost."""
    import jax
    import jax.numpy as jnp
    from rsoxr_harness import lm as L
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    n_g, n_x = 60, 40
    Mg = jnp.asarray(rng.normal(size=(n_g, n_x)) / 6)
    y = jnp.asarray(rng.normal(size=n_g - 1))
    G = lambda x: Mg @ x[:n_x] + 1.0
    R = lambda g, x: x[n_x] * (g[1:] ** 2 + 0.3 * g[:-1]) - y                   # each residual sees 2 neighbouring g
    x0 = np.concatenate([rng.normal(size=n_x) * 0.1, [1.0]])
    lb, ub = np.full(n_x + 1, -5.0), np.full(n_x + 1, 5.0)
    ch = L._chain_setup((G, R, np.array([n_x])), jnp.asarray(x0), lb, ub, 64, 0, max_frac=1.0)
    assert ch is not None and ch["ncol"] <= 4, ch and ch["ncol"]
    res, jac = ch["fns"](ch["consts"])
    Jd = jax.jacfwd(lambda x: R(G(x), x))(jnp.asarray(x0))
    assert np.abs(np.asarray(jac(jnp.asarray(x0))) - np.asarray(Jd)).max() < 1e-10
    # real problem
    from rsoxr_harness import escan as X
    from rsoxr_harness.__main__ import main
    from jax.flatten_util import ravel_pytree
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    scan = _write_escan(p)
    p.add_escan(name="chain", model="Model1", scans=[scan], angle=False, fix_offset=False, max_nfev=15, sigma_data=0.1,
                kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}])
    pr = X.Problem(p, p.get_escan("chain"), log=lambda *_: None, workers=2)
    p0, lbp, ubp = pr.seed_vector()
    p0j = jnp.asarray(p0)
    _, unravel = ravel_pytree(pr.paths(p0j))
    stages = (lambda q: ravel_pytree(pr.paths(q))[0], lambda g, q: pr.residual_from(unravel(g), q), pr.direct_params())
    ch = L._chain_setup(stages, p0j, lbp, ubp, 64, 0, max_frac=1.0)
    assert ch is not None
    res, jac = ch["fns"](ch["consts"])
    xr = jnp.asarray(np.clip(p0 * (1 + 0.01 * rng.normal(size=p0.size)), lbp, ubp))
    Jd = np.asarray(jax.jacfwd(pr.residual)(xr))
    Jc = np.asarray(jac(xr))
    assert np.abs(Jc - Jd).max() < 1e-8 * max(1.0, np.abs(Jd).max()), np.abs(Jc - Jd).max()
    assert np.allclose(np.asarray(res(xr)), np.asarray(pr.residual(xr)))


def test_escan_density_as_fit_parameter():
    """density_bounds on a KK layer: ρ is a smooth parameter of the one fit (sld = ρ·a + M x_int, isld ends = ρ·ai).
    A free-density Problem evaluated at ρ' equals a Problem built at fixed ρ' (same interior isld)."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    from rsoxr_harness import escan as X
    from rsoxr_harness.__main__ import main
    p = synthetic()
    if not p.has_fits("Model1"):
        _m1(p)
        assert main(["run", "fit", "-p", p.path, "--models", "Model1"] + _TINY) == 0
    scan = _write_escan(p)
    base = dict(model="Model1", scans=[scan], angle=False, fix_offset=True, max_nfev=15, sigma_data=0.1)
    _raises(ValueError, X.EscanSpec, name="bad", kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05,
                                                       "density_bounds": [1.5, 0.5]}], **base)
    p.add_escan(name="rfree", kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05,
                                   "density_bounds": [0.6, 1.6]}], **base)
    p.add_escan(name="rfix", kk=[{"layer": "Film", "formula": "C8H8", "density": 1.3}], **base)
    q = lambda *_: None
    A = X.Problem(p, p.get_escan("rfree"), log=q, workers=2)
    B = X.Problem(p, p.get_escan("rfix"), log=q, workers=2)
    pa, lba, uba = A.seed_vector()
    pb, _, _ = B.seed_vector()
    assert ("rho", "Film") in A.idx and ("rho", "Film") not in B.idx and A.NP == B.NP + 1
    assert lba[A.idx[("rho", "Film")]] == 0.6 and uba[A.idx[("rho", "Film")]] == 1.6
    assert np.isclose(pa[A.idx[("rho", "Film")]], 1.05)
    xi = pa[A.idx[("x", "Film")]]
    pb[B.idx[("x", "Film")]] = xi
    pa[A.idx[("rho", "Film")]] = 1.3
    sa, ia, _, _ = A.paths(pa)["Film"]
    sb, ib, _, _ = B.paths(pb)["Film"]
    assert np.abs(np.asarray(sa) - np.asarray(sb)).max() < 5e-8, np.abs(np.asarray(sa) - np.asarray(sb)).max()
    assert np.abs(np.asarray(ia) - np.asarray(ib)).max() < 5e-8
    # the real-part level actually moves with ρ (otherwise the parameter would be useless)
    pa2 = pa.copy()
    pa2[A.idx[("rho", "Film")]] = 1.0
    assert np.abs(np.asarray(A.paths(pa2)["Film"][0]) - np.asarray(sa)).max() > 0.1
    s = X.run(p, "rfree", start="model", workers=2, log=q)
    rho = s["params"]["density:Film"]
    assert 0.6 <= rho <= 1.6 and np.isfinite(s["cost"]), (rho, s["cost"])
    assert "density:Film" not in X.run(p, "rfix", start="model", workers=2, log=q)["params"]


def test_optics_tables_fast_match_per_table():
    """dh/dmu/dw tables from the response matrix (M·d, no kkcalc transforms) equal the per-table kkcalc path."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import rsoxr_harness.optics as OPT
    import rsoxr_harness.kkresponse as KRSP
    p = synthetic()
    _optics_peak_model(p)
    r = _optics_recipe()
    quiet = lambda *_: None
    fast = OPT.component_tables(p, r, "Film", log=quiet)
    shutil.rmtree(os.path.join(p.path, "optics"))                           # drop the cached tables
    orig = KRSP.grid_matrix

    def _no_fast(*a, **k):
        raise ImportError("forced per-table path")
    KRSP.grid_matrix = _no_fast
    try:
        slow = OPT.component_tables(p, r, "Film", log=quiet)
    finally:
        KRSP.grid_matrix = orig
    assert [k for k, _ in fast["tables"]] == [k for k, _ in slow["tables"]]
    assert any(k.startswith("dmu:") for k, _ in fast["tables"])
    for (k, a), (_, b) in zip(fast["tables"], slow["tables"]):
        assert a.shape == b.shape and np.allclose(a[:, 0], b[:, 0])
        d = np.abs(a[:, 1:] - b[:, 1:]).max()
        assert d < 2e-8 * max(1.0, np.abs(b[:, 1:]).max()), (k, d)


def test_optics_recipe_spec():
    r = _optics_recipe(mix=[{"name": "B", "material": "SiO2", "coef": (0, 1, 0.2)}])
    assert R.ModelRecipe.from_json(json.loads(json.dumps(r.to_json()))).to_json() == r.to_json()
    assert r.is_linked and r.has_shared_optics                       # shared coefficients = global fit
    assert not _optics_recipe(shared=False).is_linked
    assert not _optics_recipe(peaks=False, scale=1.0).has_shared_optics      # nothing free
    assert r.materials_used() == ["Film", "SiO2", "Si"] or "SiO2" in r.materials_used()
    txt = R.layer_table(r)
    assert "optics Film" in txt and "building block pm" in txt and "shared across energies" in txt
    errs, warns = R.validate(r, {"Film", "SiO2", "Si"})
    assert not errs, errs
    errs, _ = R.validate(r, {"Film", "Si"})
    assert any("mix material" in e for e in errs)
    bad = R.set_layer(r, "Film", sld_offset=R.pm_offset(1.0))
    assert any("clear sld_offset" in e for e in R.validate(bad)[0])
    _raises(ValueError, LayerSpec, "L", "Film", optics={"scale": (1.3, 0.7, 1.0)})            # hi < lo
    _raises(ValueError, LayerSpec, "L", "Film", optics={"peaks": {"model": "pm"}})            # no kk tails
    _raises(ValueError, LayerSpec, "L", "Film", optics={"mix": [{"name": "scale", "material": "A", "coef": 1.0}]})
    d = R.diff(_optics_recipe(), _optics_recipe(scale=(0.5, 1.5, 1.0)))
    assert any("optics" in x for x in d), d


def test_optics_linear_map_matches_refnx():
    """ModelsBatchBuilder's per-energy linear map reproduces refnx's slabs for shared AND per-energy
    coefficients, blends included; shared coefficients are one global parameter."""
    from gpu_reflect import ModelsBatchBuilder, extract_free_params
    p = synthetic()
    _optics_peak_model(p)
    if "Film2" not in p.cfg["materials"]:
        t = p.material_array("Film").copy()
        t[:, 1] = 3.0 + 0.1 * (t[:, 0] - 280)
        t[:, 2] = 0.5 + 0.3 * np.exp(-((t[:, 0] - 288) / 2.0) ** 2)
        path = os.path.join(p.path, "Film2.csv")
        np.savetxt(path, t, delimiter=",", header="Energy,SLD_Real,SLD_Imag", comments="")
        p.add_material("Film2", kind="file", path=path)
    mix = [{"name": "B", "material": "Film2", "coef": (0, 1, 0.3)}]
    rng = np.random.default_rng(3)
    for shared in (True, False):
        p.add_model(_optics_recipe("OL", shared=shared, mix=mix), overwrite=True)
        built = p.build_objectives("OL")
        objs = built["objectives"]
        elist = sorted(objs)
        mb = ModelsBatchBuilder(objs, elist)
        assert mb._linear and mb._lin
        names = [q.name for q in mb.free_params]
        assert "Film - c:scale" in names and "Film - c:B" in names and "Film - dmu:p1" in names
        lo, hi = mb.bounds[:, 0], mb.bounds[:, 1]
        pop = lo + (hi - lo) * rng.random((len(elist), 5, mb.n_free))
        if shared:                                    # one parameter object → one value at every energy
            for k, n in enumerate(names):
                if n.startswith("Film - ") and ":" in n:
                    pop[:, :, k] = pop[0, :, k][None, :]
        layers, _, _ = mb.build_batch(pop)
        layers = layers.reshape(len(elist), 5, -1, 4)
        worst = 0.0
        for ie, e in enumerate(elist):
            fp = extract_free_params(objs[e])
            for ip in range(5):
                for q, v in zip(fp, pop[ie, ip]):
                    q.value = float(v)
                worst = max(worst, np.abs(objs[e].model.structure.slabs()[:, :4]
                                          - layers[ie, ip]).max())
        assert worst < 1e-6, worst
        if shared:
            g = p.build_global("OL")
            ck = g["checks"]
            assert ck["n_shared"] == 8                   # scale, B, 3 x 2 peak terms (dh, dmu, dw) -> 8 coefficients
            assert ck["n_global"] == ck["n_independent"] - (ck["n_energies"] - 1) * 8
            for st in g["structures"]:
                lay = [c for c in st if c.name == "Film"][0]
                assert getattr(lay, "linear_optics", False)
                assert any(q is g["shared_params"][("Film", "c:scale")] for q in lay.coefs)
        else:
            assert not p.get_model("OL").is_linked
            a, b = (objs[elist[0]].model.structure, objs[elist[1]].model.structure)
            ca = [c for c in a if c.name == "Film"][0].coefs[0]
            cb = [c for c in b if c.name == "Film"][0].coefs[0]
            assert ca is not cb
    p.remove_model("OL")


def _optics_exact_recipe(name="OX", shared=True, mix=None, pos=0.8, fw=0.3, hf=0.5):
    r = _optics_recipe(name, shared=shared, mix=mix)
    pk = r.layers[1].optics["peaks"]
    pk.update(pos_flex=pos, fwhm_flex=fw, height=hf, exact=True)
    return r


def test_optics_exact_peaks():
    """Exact (nonlinear) building-block peaks: (a) the device slabs (JAX scatter and NumPy build_batch) equal refnx's
    constrained SLDs for shared and per-energy coefficients with a blend; (b) at small pos / fw they reduce to the
    linear map with dmu = heff·pos, dw = heff·fw; (c) at a large shift the real part equals an independent kkcalc
    transform of the shifted peak (the first-order table is off there)."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import jax.numpy as jnp
    import rsoxr_harness.optics as OPT
    from gpu_reflect import ModelsBatchBuilder, extract_free_params
    p = synthetic()
    _optics_peak_model(p)
    if "Film2" not in p.cfg["materials"]:
        t = p.material_array("Film").copy()
        t[:, 1] = 3.0 + 0.1 * (t[:, 0] - 280)
        t[:, 2] = 0.5 + 0.3 * np.exp(-((t[:, 0] - 288) / 2.0) ** 2)
        path = os.path.join(p.path, "Film2.csv")
        np.savetxt(path, t, delimiter=",", header="Energy,SLD_Real,SLD_Imag", comments="")
        p.add_material("Film2", kind="file", path=path)
    mix = [{"name": "B", "material": "Film2", "coef": (0, 1, 0.3)}]
    rng = np.random.default_rng(5)
    for shared in (True, False):                                                         # (a)
        p.add_model(_optics_exact_recipe("OX", shared=shared, mix=mix), overwrite=True)
        objs = p.build_objectives("OX")["objectives"]
        elist = sorted(objs)
        mb = ModelsBatchBuilder(objs, elist)
        assert len(mb._exact) == 1 and mb._exact[0][1].shared == shared
        names = [q.name for q in mb.free_params]
        assert "Film - pos:p1" in names and "Film - fw:p2" in names and "Film - dmu:p1" not in names
        lo, hi = mb.bounds[:, 0], mb.bounds[:, 1]
        pop = lo + (hi - lo) * rng.random((len(elist), 4, mb.n_free))
        if shared:
            for k, n in enumerate(names):
                if n.startswith("Film - ") and ":" in n:
                    pop[:, :, k] = pop[0, :, k][None, :]
        dev = np.asarray(mb._scatter_fn(jnp.asarray(pop))[0])
        npy = mb.build_batch(pop)[0].reshape(len(elist), 4, -1, 4)
        worst = 0.0
        for ie, e in enumerate(elist):
            fp = extract_free_params(objs[e])
            for ip in range(4):
                for q, v in zip(fp, pop[ie, ip]):
                    q.value = float(v)
                sl = objs[e].model.structure.slabs()[:, :4]
                worst = max(worst, np.abs(sl - dev[ie, ip]).max(), np.abs(sl - npy[ie, ip]).max())
        assert worst < 1e-6, worst
    # (b) linear limit
    p.add_model(_optics_exact_recipe("OX"), overwrite=True)
    r_lin = _optics_recipe("OL")
    r_lin.layers[1].optics["peaks"].update(pos_flex=0.8, fwhm_flex=0.3, height=0.5)
    p.add_model(r_lin, overwrite=True)
    gx, gl = p.build_global("OX"), p.build_global("OL")
    vals = {"scale": 1.07, "p1": (0.3, 0.004, 0.002), "p2": (-0.2, -0.003, 0.0015)}   # dh, pos, fw
    for g, exact in ((gx, True), (gl, False)):
        sp = g["shared_params"]
        sp[("Film", "c:scale")].value = vals["scale"]
        for n in ("p1", "p2"):
            dh, pos, fw = vals[n]
            h = {"p1": 2.0, "p2": 1.0}[n]
            heff = vals["scale"] * h + dh
            sp[("Film", f"dh:{n}")].value = dh
            if exact:
                sp[("Film", f"pos:{n}")].value, sp[("Film", f"fw:{n}")].value = pos, fw
            else:
                sp[("Film", f"dmu:{n}")].value, sp[("Film", f"dw:{n}")].value = heff * pos, heff * fw
    for o_x, o_l in zip(gx["objectives"], gl["objectives"]):
        a, b = (o.model.structure.slabs()[:, :4] for o in (o_x, o_l))
        assert np.abs(a - b).max() < 2e-4 * max(1.0, np.abs(b).max()), np.abs(a - b).max()
    # (c) large shift vs an independent kkcalc transform
    comp = OPT.component_tables(p, p.get_model("OX"), "Film", log=lambda *_: None)
    ex = comp["exact"]
    v = {"c:scale": 1.0, "dh:p1": 0.3, "pos:p1": 0.7, "fw:p1": 0.25, "dh:p2": 0.0, "pos:p2": -0.5, "fw:p2": 0.0}
    pert = ex.pert_np(v)
    E = ex.E
    f, d = "C8H8", 1.05
    win = [E[0], E[-1]]
    base = p.material_array("Film")[:, :3]
    x_seed = np.maximum(np.interp(E, base[:, 0], base[:, 2]), 1e-3)
    _, it = OPT._kk_call((E, x_seed, f, d, win))
    x0 = x_seed.copy()
    x0[0], x0[-1] = it[0], it[-1]
    s0, _ = OPT._kk_call((E, x0, f, d, win))
    s1, _ = OPT._kk_call((E, x0 + pert, f, d, win))
    assert np.abs(ex.Mint[:, :] @ pert[1:-1] - (s1 - s0)).max() < 1e-6 * max(1.0, np.abs(s1 - s0).max()), \
        np.abs(ex.Mint @ pert[1:-1] - (s1 - s0)).max()
    # the first-order table is visibly off at this shift (that is what the exact mode is for)
    assert OPT.tangent_error(285.5, 1.5, 0.7, 0.0) > 0.05
    # (d) a stack mixing an exact building-block layer, a first-order one and an ordinary per-energy SLD layer
    ox = _optics_exact_recipe("OX").layers[1].optics
    lin = {"scale": (0.8, 1.2, 1.0), "shared": True, "peaks": {"model": "pm", "which": ["p1"],
           "kk": {"formula": "C8H8", "density": 1.05}, "height": 0.4, "pos_flex": 0.1, "fwhm_flex": 0.05}}
    r = R.ModelRecipe(name="MS", layers=[
        LayerSpec("air"), LayerSpec("Cap", "Film", 40, 3, (30, 50, True), (1, 8, True), optics=lin),
        LayerSpec("Film", "Film", 250, 5, (230, 270, True), (1, 10, True), optics=ox),
        LayerSpec("SiO2", "SiO2", 15, 3, (10, 20, True), (1, 6, True)), LayerSpec("Si", "Si", 0, 4, (0, 0, False), (3, 5, False))],
        instrument=R.InstrumentSpec(scale=1.0, bkg=1e-6, vary_bkg=False, dq=1.0, scale_bounds=(0.5, 2.0)))
    p.add_model(r, overwrite=True)
    g = p.build_global("MS")
    assert g["checks"]["n_shared"] == 11 and ("Film", "pos:p1") in g["shared_params"] and ("Cap", "dmu:p1") in g["shared_params"]
    objs = p.build_objectives("MS")["objectives"]
    elist = sorted(objs)
    mb = ModelsBatchBuilder(objs, elist)
    assert [row for row, *_ in mb._exact] == [2] and mb._lin
    names = [q.name for q in mb.free_params]
    lo, hi = mb.bounds[:, 0], mb.bounds[:, 1]
    pop = lo + (hi - lo) * rng.random((len(elist), 3, mb.n_free))
    for k_, n in enumerate(names):
        if n.split(" - ")[0] in ("Film", "Cap") and ":" in n:
            pop[:, :, k_] = pop[0, :, k_][None, :]
    dev = np.asarray(mb._scatter_fn(jnp.asarray(pop))[0])
    for ie, e in enumerate(elist):
        fp = extract_free_params(objs[e])
        for ip in range(3):
            for q, v in zip(fp, pop[ie, ip]):
                q.value = float(v)
            assert np.abs(objs[e].model.structure.slabs()[:, :4] - dev[ie, ip]).max() < 1e-6


def test_optics_global_fit_recovers_truth():
    """Global CMA-ES of a building-block layer (scale + peak heights + small position / FWHM terms)
    recovers the coefficients that generated the data; derived SLDs are stored per energy."""
    import glob
    import tempfile
    from rsoxr_harness.__main__ import main
    from rsoxr_harness.analysis import param_table
    d = tempfile.mkdtemp(prefix="rsoxr_optics_")
    try:
        p0 = make_synthetic_project(d, energies=tuple(np.arange(282.0, 289.5, 1.0)))
        _optics_peak_model(p0)
        p0.add_model(_optics_recipe())
        b = p0.build_global("O1")
        truth = {"Film - c:scale": 1.12, "Film - dh:p1": 0.6, "Film - dmu:p1": 0.25, "Film - dw:p1": 0.0,
                 "Film - dh:p2": -0.3, "Film - dmu:p2": 0.0, "Film - dw:p2": 0.15}
        for sp in b["shared_params"].values():
            sp.value = truth[sp.name]
        for o in b["objectives"]:
            for q in o.parameters.flattened():
                if q.name == "Film - thick":
                    q.value = 252.0
                if q.name == "SiO2 - thick":
                    q.value = 14.0
        data_dir = p0.cfg["data"]["folder"]
        for e, o in zip(b["energy_list"], b["objectives"]):
            r = o.model(o.data.x)
            f = glob.glob(os.path.join(data_dir, f"*{e:.1f}eV*"))[0]
            np.savetxt(f, np.column_stack([o.data.x, r, 0.03 * r]))
        p = FitProject.create(os.path.join(d, "proj2"), "Synth", data_dir, file_type="all")
        for n in ("Film", "Si", "SiO2"):
            p.add_material(n, source=p0.material(n))
        p.cfg["nexafs_models"] = p0.cfg["nexafs_models"]
        p.save()
        p.add_model(_optics_recipe())
        assert main(["run", "fit", "-p", p.path, "--models", "O1", "--cpu", "--popsize", "96",
                     "--gens", "400", "--tol", "0"]) == 0
        pt = param_table(p.h5_path, "Synth", ["O1"])
        for n, v in truth.items():
            vals = pt[pt.param == n].value
            assert len(vals) == 8 and np.allclose(vals, vals.iloc[0]), n      # one value at every energy
        got = lambda n: float(pt[pt.param == n].value.iloc[0])
        assert abs(got("Film - c:scale") - 1.12) < 0.02
        assert abs(got("Film - dh:p1") - 0.6) < 0.15 and abs(got("Film - dh:p2") + 0.3) < 0.15
        assert abs(got("Film - dmu:p1") - 0.25) < 0.15
        assert abs(got("Film - thick") - 252.0) < 3.0
        sld = pt[pt.param == "Film - sld"].value
        assert sld.nunique() == 8 and not np.allclose(sld, sld.iloc[0])     # derived, energy dependent
        # reload (the NUTS / JAXNS entry point) reproduces the stored chi2 with constrained SLDs
        from rsoxr_harness.project import load_best
        lb = load_best(p, "O1")
        assert len(lb["objectives"]) == 8
        eff = main(["show", "-p", p.path, "O1"])
        assert eff in (0, None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_optics_reference_model_and_composition():
    """peaks.reference='model': the layer's reference spectrum is the building block itself; isld = peak model at E+shift
    on the KK grid, tails and real part follow the kk formula / density (density rescales both end nodes and the real
    offset), and rsoxr_harness.composition re-fits at other densities / formulas, warm-started, without saving."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import copy
    import rsoxr_harness.optics as OPT
    from rsoxr_harness import composition as CO, nexafs as N
    p = synthetic()
    _optics_peak_model(p)
    r = _optics_exact_recipe("OREF")
    r.layers[1].optics["peaks"].update(reference="model", window=[270.0, 300.0])
    assert R.normalize_optics(copy.deepcopy(r.layers[1].optics))["peaks"]["reference"] == "model"
    assert "reference" not in _optics_exact_recipe("OREF2").layers[1].optics["peaks"]       # recipe hash stays stable
    pk = r.layers[1].optics["peaks"]
    Ed = sorted(p.energies)
    t1 = OPT.model_reference(p, R.normalize_optics(copy.deepcopy(r.layers[1].optics))["peaks"], Ed, log=lambda *a: None)
    m, sh = OPT._peak_model(p, pk)
    mid = (t1[:, 0] > 272) & (t1[:, 0] < 298)
    want = np.maximum(N.evaluate(m, t1[:, 0] + sh + pk.get("shift", 0.0)), 1e-3)
    assert np.allclose(t1[mid, 2][1:-1], want[mid][1:-1], atol=1e-6), "isld must equal the peak model inside the grid"
    r2 = CO.with_composition(r, "Film", density=2.1)
    t2 = OPT.model_reference(p, R.normalize_optics(copy.deepcopy(r2.layers[1].optics))["peaks"], Ed, log=lambda *a: None)
    assert abs(t2[0, 2] / t1[0, 2] - 2.1 / 1.05) < 1e-6 and abs(t2[-1, 2] / t1[-1, 2] - 2.1 / 1.05) < 1e-6
    assert not np.allclose(t1[:, 1], t2[:, 1]), "real part must follow the density"
    p.add_model(r, overwrite=True)
    x, c, info = CO.fit_recipe(p, r, popsize=40, gens=30, seed=1)
    rows = CO.density_profile(p, "OREF", "Film", [1.0, 1.05, 1.1], x_start=x, popsize=40, gens=30, log=None)
    assert [q["rho"] for q in rows] == [1.0, 1.05, 1.1] and all(np.isfinite(q["chi2"]) for q in rows)
    rho_m, c_m, c2 = CO.parabola_min([1.0, 1.05, 1.1, 1.15, 1.2], [4.0, 1.0, 0.0, 1.0, 4.0])
    assert abs(rho_m - 1.1) < 1e-9 and c_m < 1e-9


def test_optics_reference_composition_levels():
    """peaks.reference='composition': the pre-/post-edge isld levels are the formula's tabulated (Henke) absorption x
    density (agreeing with kkcalc's own end nodes), the peaks scale with the carbon atom density relative to kk_ref, the
    stage-1 ('model') and stage-2 tables agree at the reference composition up to the level difference, a global fit with
    the composition-derived reference runs and `composition.formula_scan` works on it."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import copy
    import rsoxr_harness.optics as OPT
    from rsoxr_harness import composition as CO, kkresponse as KR
    p = synthetic()
    _optics_peak_model(p)
    from rsoxr_harness import nexafs as N
    if "pme" not in N.model_names(p):                                       # the peak model needs one edge
        N.new_peak_model(p, "pme", [N.peak("p1", 285.5, 1.5, 2.0), N.peak("p2", 287.5, 2.0, 1.0)],
                         edges=[N.edge(288.0, 1.0, width=0.6, decay=0.0)])
    r = _optics_exact_recipe("OCOMP")
    pk = r.layers[1].optics["peaks"]
    pk.update(model="pme", reference="composition", window=[270.0, 300.0], kk={"formula": "C8H8", "density": 1.05},
              kk_ref={"formula": "C8H8", "density": 1.05})
    r.layers[1].optics["scale"] = 1.0
    nrm = lambda q: R.normalize_optics(copy.deepcopy(q.layers[1].optics))["peaks"]
    Ed = sorted(p.energies)
    t1 = OPT.model_reference(p, nrm(r), Ed, log=lambda *a: None)
    E = t1[:, 0]
    T, Tp = OPT.henke_isld("C8H8", E)
    off = KR.load_offsets(os.path.join(p.path, "optics"), E, "C8H8")
    assert abs(T[0] * 1.05 - t1[0, 2]) < 1e-6 and abs(T[0] - off[1][0]) < 1e-5 and abs(T[-1] - off[1][1]) < 1e-5
    Ef = np.arange(283.0, 286.0, 0.02)                                          # T_pre is continuous across the C K edge ramp
    _, Tpf = OPT.henke_isld("C8H8", Ef)
    assert np.abs(np.diff(Tpf)).max() < 5e-3, "carbon pre-edge extrapolation must not jump at the edge"
    assert np.all(Tp <= T + 2e-3) and np.abs(T - Tp)[E < 283.0].max() == 0.0      # the carbon K step only above the edge
    r2 = CO.with_composition(r, "Film", density=2.1)
    t2 = OPT.model_reference(p, nrm(r2), Ed, log=lambda *a: None)
    assert abs(t2[0, 2] / t1[0, 2] - 2.0) < 1e-6                                # pre-edge level follows density
    assert abs(OPT.carbon_ratio(nrm(r2)) - 2.0) < 1e-9
    r3 = CO.with_composition(r, "Film", formula="C4H8")
    assert abs(OPT.carbon_ratio(nrm(r3)) - (4 / 56.1) / (8 / 104.15)) < 2e-3          # n_C/M ratio at equal density
    try:
        R.normalize_optics(copy.deepcopy({**r.layers[1].optics, "peaks": {**pk, "kk_ref": None}}))
        raise AssertionError("kk_ref must be required")
    except ValueError:
        pass
    p.add_model(r, overwrite=True)
    rows = CO.formula_scan(p, "OCOMP", "Film", ["C8H8", "C6H8"], popsize=40, gens=20, log=None)
    assert len(rows) == 2 and all(np.isfinite(q["chi2"]) for q in rows)


def test_global_residual_and_lm_refit():
    """FastGlobalFitness.residual_jax: Σ r² equals the CMA-ES fitness (fp64 vs fp32 Parratt, 1e-3) and composition.fit_recipe_lm
    (on-device bounded LM of the linked recipe, nothing saved) lowers χ² from a perturbed start."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import jax.numpy as jnp
    from rsoxr_harness import composition as CO
    from rsoxr_harness.gpu_global import FastGlobalFitness
    p = synthetic()
    _optics_peak_model(p)
    r = _optics_exact_recipe("OLM")
    r.layers[1].optics["peaks"].update(reference="model", window=[270.0, 300.0])
    p.add_model(r, overwrite=True)
    g = p.build_global(r)
    b = FastGlobalFitness(g)
    x = np.array([q.value for q in g["global_objective"].varying_parameters()], float)
    rr = np.asarray(b.residual_jax()(jnp.asarray(x)))
    f = float(b.fitness(x[None, :])[0])
    assert abs(float(np.sum(rr ** 2)) / f - 1.0) < 1e-3, (float(np.sum(rr ** 2)), f)
    rng = np.random.default_rng(3)
    xs = np.clip(x + 0.02 * (b.bounds[:, 1] - b.bounds[:, 0]) * rng.standard_normal(x.size), b.bounds[:, 0], b.bounds[:, 1])
    c_start = float(np.sum(np.asarray(b.residual_jax()(jnp.asarray(xs))) ** 2))
    xl, cl, info = CO.fit_recipe_lm(p, r, x_start=xs, max_nfev=40)
    assert cl < c_start and info["nfev"] > 1 and np.all(xl >= b.bounds[:, 0] - 1e-12) and np.all(xl <= b.bounds[:, 1] + 1e-12)


def test_global_sampling_linked():
    """global_sampling: log-likelihood = −½ Σ r² (= −½ the CMA-ES fitness unnormalised, per-energy 1/n_q when normalised), finite
    gradient; `run nuts / jaxns` on an energy-linked model go through the global pathway (stored under <method>_global.*),
    the per-energy samplers of an unlinked model are unchanged, and `unc` / analysis readers see the result."""
    import jax
    import jax.numpy as jnp
    from rsoxr_harness.__main__ import main
    from rsoxr_harness import analysis as A, global_sampling as GS
    p = synthetic()
    _m1(p)
    p.derive("Model1", "GS1", [{"op": "link", "layer": "Film"}, {"op": "link", "layer": "SiO2", "params": "thickness"},
                               {"op": "link_energies", "erange": [279, 291]}], overwrite=True)
    assert main(["run", "fit", "-p", p.path, "--models", "GS1"] + _TINY) == 0
    prob = GS.make_problem(p, "GS1", normalize=False)
    x = jnp.asarray(prob.x0)
    f = float(prob.builder.fitness(prob.x0[None, :])[0])
    assert abs(-2.0 * float(prob.log_like(x)) / f - 1.0) < 1e-3, (float(prob.log_like(x)), f)
    pn = GS.GlobalProblem(prob.g, prob.x0, normalize=True)
    rr = np.asarray(prob.residual(x)).reshape(pn.n_energies, -1)
    want = float(np.sum(rr ** 2 / pn.n_q[:, None]))
    assert abs(-2.0 * float(pn.log_like(x)) / want - 1.0) < 1e-9
    gr = np.asarray(jax.grad(pn.log_like)(x))
    assert gr.shape == (pn.n,) and np.all(np.isfinite(gr))
    assert pn.names == prob.names and len(set(pn.unique_prior_names())) == pn.n
    tiny_n = {k: v for k, v in _TINY_NUTS.items() if k != "normalize"}
    job = _sample(p, "nuts", "GS1", [280.0, 285.0, 290.0], tiny_n, force=False, criteria="best", normalize=True)
    assert os.path.exists(p.gunc_path("GS1", "nuts")) and not os.path.exists(p.unc_path("GS1", "nuts", 285.0))
    meta, res = A.global_uncertainty(p, "GS1", "nuts", load=True)
    assert meta["global"] and meta["n_energies"] == 3 and res.samples_bounded.shape[-1] == len(meta["param_names"])
    lb, ub = prob.lb, prob.ub
    assert np.all(res.samples_bounded >= lb - 1e-9) and np.all(res.samples_bounded <= ub + 1e-9)
    tiny_j = {k: v for k, v in _TINY_JAXNS.items() if k != "normalize"}
    _sample(p, "jaxns", "GS1", [280.0, 285.0, 290.0], tiny_j, force=False, criteria="best", normalize=True)
    mj, rj = A.global_uncertainty(p, "GS1", "jaxns", load=True)
    assert np.isfinite(mj["log_Z_mean"]) and rj.samples.shape[1] == pn.n
    tab = A.global_posterior_table(p, "GS1", "jaxns")
    assert list(tab.columns) == ["param", "median", "lo", "hi", "std"] and len(tab) == pn.n
    assert main(["unc", "-p", p.path, "--models", "GS1"]) == 0
    assert main(["run", "nuts", "-p", p.path, "--models", "GS1", "--energies", "285"]) == 2      # all energies at once
    # cached: a second job is a no-op, --force reruns
    j2 = _sample(p, "nuts", "GS1", [280.0, 285.0, 290.0], tiny_n, force=False, criteria="best", normalize=True)
    assert j2["outputs"].get("skipped_cached")


def test_free_composition_matches_fixed_route_and_recovers_truth():
    """optics.peaks.composition (free atom counts + density, evaluated on the device from per-element tables):
    (a) with every composition coefficient fixed it equals the fixed kk formula / density route (reference='composition');
    (b) the device twin agrees with the refnx constraint (chi2 of the global objective); (c) LM recovers a known density and
    oxygen count from data simulated with them; (d) recipe validation (one count must be fixed, exact + shared needed)."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import copy
    import glob
    import tempfile
    import jax.numpy as jnp
    from rsoxr_harness import composition as CO, nexafs as N
    from rsoxr_harness.gpu_global import FastGlobalFitness
    d = tempfile.mkdtemp(prefix="rsoxr_freecomp_")
    try:
        p0 = make_synthetic_project(d, energies=tuple(np.arange(276.0, 296.1, 2.0)))
        N.new_peak_model(p0, "pme", [N.peak("p1", 285.5, 1.5, 2.0), N.peak("p2", 287.5, 2.0, 1.0)],
                         edges=[N.edge(288.0, 1.0, width=0.6, decay=0.0)])

        def recipe(name, counts, dens):
            r = _optics_exact_recipe(name)
            pk = r.layers[1].optics["peaks"]
            pk.update(model="pme", reference="composition", window=[270.0, 300.0], kk={"formula": "C8H8", "density": 1.05},
                      kk_ref={"formula": "C8H8", "density": 1.05}, height=0.5, pos_flex=0.0, fwhm_flex=0.0)
            if counts is not None:
                pk["composition"] = {"counts": counts, "density": dens}
            r.layers[1].optics["scale"] = 1.0
            return r
        # (a) all fixed == fixed route at the same composition
        p0.add_model(recipe("FIXED", None, None), overwrite=True)
        r_fix = recipe("FIXED", None, None)
        r_fix.layers[1].optics["peaks"]["kk"] = {"formula": "C8H8O2", "density": 1.2}
        p0.add_model(r_fix, overwrite=True)
        p0.add_model(recipe("FREE0", {"C": 8, "H": 8, "O": 2}, 1.2), overwrite=True)
        gA, gB = p0.build_global("FIXED"), p0.build_global("FREE0")
        bA, bB = FastGlobalFitness(gA), FastGlobalFitness(gB)
        xA = np.array([q.value for q in gA["global_objective"].varying_parameters()])
        xB = np.array([q.value for q in gB["global_objective"].varying_parameters()])
        assert np.allclose(xA, xB)
        rA = np.asarray(bA.residual_jax()(jnp.asarray(xA)))
        rB = np.asarray(bB.residual_jax()(jnp.asarray(xB)))
        assert np.abs(rA - rB).max() < 1e-5 * max(1.0, np.abs(rA).max()), np.abs(rA - rB).max()          # (a)
        assert abs(float(gA["global_objective"].chisqr()) / float(gB["global_objective"].chisqr()) - 1) < 1e-6  # (b) refnx path
        assert abs(float(np.sum(rB ** 2)) / float(gB["global_objective"].chisqr()) - 1) < 2e-3
        # (c) simulate data at O = 3, rho = 1.25 and recover them by LM
        p0.add_model(recipe("TRUTH", {"C": 8, "H": 8, "O": 3}, 1.25), overwrite=True)
        gT = p0.build_global("TRUTH")
        data_dir = p0.cfg["data"]["folder"]
        for e, o in zip(gT["energy_list"], gT["objectives"]):
            rr = o.model(o.data.x)
            f = glob.glob(os.path.join(data_dir, f"*{e:.1f}eV*"))[0]
            np.savetxt(f, np.column_stack([o.data.x, rr, 0.03 * rr]))
        p = FitProject.create(os.path.join(d, "proj2"), "Synth", data_dir, file_type="all")
        for n in ("Film", "Si", "SiO2"):
            p.add_material(n, source=p0.material(n))
        p.cfg["nexafs_models"] = p0.cfg["nexafs_models"]
        p.save()
        rf = recipe("FREE", {"C": 8, "H": 8, "O": [0.0, 6.0, 1.0]}, [0.8, 1.6, 1.0])
        rf.layers[1].thickness_bounds = (250.0, 250.0, False)
        p.add_model(rf, overwrite=True)
        x, c, info = CO.fit_recipe_lm(p, rf, max_nfev=300)
        got = dict(zip(info["param_names"], x))
        assert abs(got["Film - rho"] - 1.25) < 0.05 and abs(got["Film - n:O"] - 3.0) < 0.5, got
        # (d) validation
        rr_ = recipe("X", {"C": [4, 12, 8], "H": [4, 12, 8], "O": [0, 4, 2]}, 1.2)
        try:
            R.normalize_optics(copy.deepcopy(rr_.layers[1].optics))
            raise AssertionError("all counts free must be rejected")
        except ValueError:
            pass
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_multi_edge_building_block_and_link_groups():
    """optics.peaks.edges (C K + O K building blocks in one layer) and links.groups: (a) kk_grid splits distant energy clusters;
    (b) recipe validation; (c) fixed-formula route == free-composition route (all counts fixed) over both edges, device and
    refnx; each edge's peak ratio is 1 at the composition its model was normalised to; (d) LM recovers a known O count and
    density from data simulated over both edges, and (e) different film thicknesses at the two edges are recovered when the
    thickness is shared per group (one parameter per group), while the optics coefficients stay shared by all energies."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import copy
    import glob
    import tempfile
    import jax.numpy as jnp
    import rsoxr_harness.optics as OPT
    from rsoxr_harness import composition as CO, nexafs as N
    from rsoxr_harness.gpu_global import FastGlobalFitness
    eC = tuple(np.arange(276.0, 296.1, 4.0))
    eO = tuple(np.arange(526.0, 546.1, 4.0))
    # (a) grid
    E = OPT.kk_grid(eC + eO, None, 0.1)
    gap = E[(E > 300.0) & (E < 520.0)]
    assert len(gap) < 125 and np.all(np.diff(E[(E > 297.5) & (E < 520.0)]) < 2.0001), len(gap)
    assert all(np.isclose(E, e).any() for e in eC + eO)
    E1 = OPT.kk_grid(eC, None, 0.1)
    assert np.all(np.diff(E1[(E1 > 275) & (E1 < 297)]) < 0.1001)
    d = tempfile.mkdtemp(prefix="rsoxr_multiedge_")
    try:
        p0 = make_synthetic_project(d, energies=eC + eO)
        N.new_peak_model(p0, "pmC", [N.peak("p1", 285.5, 1.5, 2.0), N.peak("p2", 287.5, 2.0, 1.0)],
                         edges=[N.edge(288.0, 1.0, width=0.6, decay=0.0)])
        N.new_peak_model(p0, "pmO", [N.peak("p1", 531.0, 1.5, 2.0), N.peak("p2", 538.0, 3.0, 1.0)],
                         edges=[N.edge(541.5, 1.0, width=2.0, decay=0.0)])
        EDGES = [{"element": "C", "model": "pmC", "kk_ref": {"formula": "C8H8", "density": 1.05}},
                 {"element": "O", "model": "pmO", "shift": 0.5, "kk_ref": {"formula": "C8H8O2", "density": 1.2}}]

        def recipe(name, counts, dens, edges=EDGES, formula="C8H8O2", rho0=1.2, groups=None, tvary=False):
            r = _optics_exact_recipe(name)
            pk = r.layers[1].optics["peaks"]
            for k in ("model", "fit"):
                pk.pop(k, None)
            pk.update(edges=copy.deepcopy(edges), reference="composition", kk={"formula": formula, "density": rho0},
                      height=0.5, pos_flex=0.0, fwhm_flex=0.0, window=None)
            if counts is not None:
                pk["composition"] = {"counts": counts, "density": dens}
            r.layers[1].optics["scale"] = 1.0
            if groups:
                r.layers[1].thickness_bounds = (230.0, 270.0, True)
                r.links = {"params": {"Film": ["thickness"]}, "energies": None, "groups": groups}
            elif not tvary:
                r.layers[1].thickness_bounds = (250.0, 250.0, False)
            return r
        # (b) validation
        nrm = lambda r_: R.normalize_optics(copy.deepcopy(r_.layers[1].optics))
        o = nrm(recipe("V", None, None))
        assert [e["element"] for e in o["peaks"]["edges"]] == ["C", "O"] and o["peaks"]["edges"][1]["shift"] == 0.5
        for bad in (EDGES + [EDGES[0]],                                                    # element twice
                    [{"element": "Si", "model": "pmC", "kk_ref": EDGES[0]["kk_ref"]}],     # not a K-edge element
                    [{"element": "C", "model": "pmC"}]):                                   # no kk_ref
            try:
                nrm(recipe("B", None, None, edges=bad))
                raise AssertionError("invalid edges accepted")
            except ValueError:
                pass
        try:
            r = recipe("B", None, None)
            r.layers[1].optics["peaks"].pop("reference")
            R.normalize_optics(copy.deepcopy(r.layers[1].optics))
            raise AssertionError("edges need reference='composition'")
        except ValueError:
            pass
        # (c) fixed == free over both edges
        p0.add_model(recipe("FIXED", None, None), overwrite=True)
        p0.add_model(recipe("FREE0", {"C": 8, "H": 8, "O": 2}, 1.2), overwrite=True)
        gA, gB = p0.build_global("FIXED"), p0.build_global("FREE0")
        bA, bB = FastGlobalFitness(gA), FastGlobalFitness(gB)
        xA = np.array([q.value for q in gA["global_objective"].varying_parameters()])
        xB = np.array([q.value for q in gB["global_objective"].varying_parameters()])
        assert np.allclose(xA, xB)
        rA = np.asarray(bA.residual_jax()(jnp.asarray(xA)))
        rB = np.asarray(bB.residual_jax()(jnp.asarray(xB)))
        assert np.abs(rA - rB).max() < 1e-5 * max(1.0, np.abs(rA).max()), np.abs(rA - rB).max()
        assert abs(float(gA["global_objective"].chisqr()) / float(gB["global_objective"].chisqr()) - 1) < 1e-6
        assert abs(float(np.sum(rB ** 2)) / float(gB["global_objective"].chisqr()) - 1) < 2e-3
        ex = [c for c in gB["structures"][0] if c.name == "Film"][0].exact_optics
        r_ = ex.comp.ratios_np([8, 8, 2], 1.2)
        assert abs(r_[1] - 1.0) < 1e-9 and r_.shape == (2,), r_                              # O edge at its own reference composition
        assert abs(ex.comp.ratios_np([8, 8, 4], 1.2)[1] / r_[1] - 2 * 136.15 / 168.15) < 5e-3      # n_O / M at equal density
        # both edges visible: C peak near 285.5, O peak near 531.5 (shift 0.5 moves the model's 531 to 530.5 on the data axis)
        re_, im_ = ex.curve_np({k: float(c) if not hasattr(c, "vary") else c.value for k, c in
                                [(k_, c_) for k_, c_ in gB["structures"][0][1].exact_coefs.items()]})
        Eg = ex.E
        pre, pkc = im_[np.argmin(abs(Eg - 280.0))], im_[np.argmin(abs(Eg - 285.5))]
        preO, pkO = im_[np.argmin(abs(Eg - 524.0))], im_[np.argmin(abs(Eg - 530.5))]
        assert pkc > 1.5 * pre and pkO > 1.5 * preO, (pre, pkc, preO, pkO)
        sel = (Eg > 541.0) & (Eg < 545.0)              # the tabulated O K edge (≈543.0 eV) lies ABOVE this model's step: no jump there
        assert np.abs(np.diff(im_[sel])).max() < 0.3 and np.abs(np.diff(re_[sel])).max() < 0.3, np.abs(np.diff(im_[sel])).max()
        # (d) LM recovers O = 3, rho = 1.25 from data over both edges
        p0.add_model(recipe("TRUTH", {"C": 8, "H": 8, "O": 3}, 1.25), overwrite=True)
        gT = p0.build_global("TRUTH")
        data_dir = p0.cfg["data"]["folder"]

        def write_data(g):
            for e, o_ in zip(g["energy_list"], g["objectives"]):
                rr = o_.model(o_.data.x)
                f = glob.glob(os.path.join(data_dir, f"*{e:.1f}eV*"))[0]
                np.savetxt(f, np.column_stack([o_.data.x, rr, 0.03 * rr]))
        write_data(gT)
        p = FitProject.create(os.path.join(d, "proj2"), "Synth", data_dir, file_type="all")
        for n in ("Film", "Si", "SiO2"):
            p.add_material(n, source=p0.material(n))
        p.cfg["nexafs_models"] = p0.cfg["nexafs_models"]
        p.save()
        rf = recipe("FREE", {"C": 8, "H": 8, "O": [0.0, 6.0, 1.0]}, [0.8, 1.6, 1.0])
        p.add_model(rf, overwrite=True)
        x, c, info = CO.fit_recipe_lm(p, p.get_model("FREE"), max_nfev=300)
        got = dict(zip(info["param_names"], x))
        assert abs(got["Film - rho"] - 1.25) < 0.05 and abs(got["Film - n:O"] - 3.0) < 0.5, got
        # (e) per-group thickness: C-edge energies at 250 Å, O-edge energies at 258 Å
        grp = {"C": [{"erange": [270.0, 300.0]}], "O": [{"erange": [520.0, 550.0]}]}
        p0.add_model(recipe("GT", {"C": 8, "H": 8, "O": 3}, 1.25, groups=grp), overwrite=True)
        gG = p0.build_global("GT")
        assert gG["checks"]["n_shared"] == 2 + 4 and sorted(k[1] for k in gG["shared_params"] if k[0] == "Film"
                                                              and "thick" in k[1]) == ["thickness@C", "thickness@O"], gG["shared_params"].keys()
        gG["shared_params"][("Film", "thickness@C")].value = 250.0
        gG["shared_params"][("Film", "thickness@O")].value = 258.0
        write_data(gG)
        p2 = FitProject.create(os.path.join(d, "proj3"), "Synth", data_dir, file_type="all")
        for n in ("Film", "Si", "SiO2"):
            p2.add_material(n, source=p0.material(n))
        p2.cfg["nexafs_models"] = p0.cfg["nexafs_models"]
        p2.save()
        rg = recipe("GFIT", {"C": 8, "H": 8, "O": [0.0, 6.0, 1.0]}, [0.8, 1.6, 1.0], groups=grp)
        p2.add_model(rg, overwrite=True)
        xg, cg, ig = CO.fit_recipe_lm(p2, p2.get_model("GFIT"), max_nfev=300)
        gotg = dict(zip(ig["param_names"], xg))
        assert abs(gotg["Film - thick@C"] - 250.0) < 3.0 and abs(gotg["Film - thick@O"] - 258.0) < 3.0, gotg
        assert abs(gotg["Film - rho"] - 1.25) < 0.06, gotg
        # (f) per-group instrument / layer settings
        rs = R.group_settings(p2.get_model("GFIT"), "O", instrument={"dq": 1.23, "scale_bounds": (0.5, 2.0)},
                              layers={"Film": {"thickness_bounds": (240.0, 270.0, True)}})
        rs.name = "GSET"
        assert rs.physics_hash() != p2.get_model("GFIT").physics_hash()
        p2.add_model(rs, overwrite=True)
        gS = p2.build_global("GSET")
        sh = gS["shared_params"]
        assert (sh[("Film", "thickness@O")].bounds.lb, sh[("Film", "thickness@C")].bounds.lb) == (240.0, 230.0)
        dqs = {e: float(o.model.dq.value) for e, o in zip(gS["energy_list"], gS["objectives"])}
        assert all(abs(v - 1.23) < 1e-9 for e, v in dqs.items() if e > 500) and all(abs(v - 1.23) > 1e-3 for e, v in dqs.items() if e < 300), dqs
        assert "group 'O' settings" in R.layer_table(p2.get_model("GSET"))
        xs_, cs_, is_ = CO.fit_recipe_lm(p2, p2.get_model("GSET"), max_nfev=100)
        assert np.isfinite(cs_)
        try:
            p2.add_model(R.group_settings(p2.get_model("FREE") if "FREE" in p2.cfg["models"] else p2.get_model("GFIT"), "X",
                                          instrument={"dq": 1.0}), overwrite=True)
            raise AssertionError("group_settings for an unknown group accepted")
        except Exception as ex_:
            assert "not a link group" in str(ex_), ex_
        # (g) different free-parameter layouts per group: SiO2 SLD offsets free on the O-edge energies only
        ro = R.group_settings(p2.get_model("GFIT"), "O",
                              layers={"SiO2": {"sld_offset": R.pm_offset(0.5, 0.2)}})
        ro.name = "GOFF"
        p2.add_model(ro, overwrite=True)
        gO = p2.build_global("GOFF")
        bO = FastGlobalFitness(gO)
        n_oe = sum(1 for e in gO["energy_list"] if e > 500)
        assert len(bO.parts) == 2 and sorted(len(pt["ix"]) for pt in bO.parts) == sorted([n_oe, len(gO["energy_list"]) - n_oe])
        assert bO.points_per_energy().shape == (len(gO["energy_list"]),)
        x0_ = np.array([prm.value for prm in gO["global_objective"].varying_parameters()])
        r_ = np.asarray(bO.residual_jax()(jnp.asarray(x0_)))
        f_ = float(bO.fitness(x0_[None, :])[0])
        assert r_.shape == bO.residual_weights().shape and abs(float(np.sum(r_ ** 2)) - f_) < 1e-3 * abs(f_) + 1e-9, (np.sum(r_ ** 2), f_)
        xo_, co_, io_ = CO.fit_recipe_lm(p2, p2.get_model("GOFF"), max_nfev=100)
        assert np.isfinite(co_) and len(io_["param_names"]) > len(is_["param_names"])
        # a model with a group missing an energy is rejected on save
        try:
            p2.add_model(recipe("GBAD", {"C": 8, "H": 8, "O": 3}, 1.25, groups={"C": [{"erange": [270.0, 300.0]}]}), overwrite=True)
            raise AssertionError("incomplete link groups accepted")
        except Exception as ex_:
            assert "link groups" in str(ex_), ex_
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_optics_exact_global_fit_recovers_large_shift():
    """Global CMA-ES with exact building-block peaks recovers a peak shift (0.7 eV on a 1.5 eV FWHM peak) and a width
    change that the first-order terms cannot represent; one value per coefficient at every energy; reload reproduces chi2."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import glob
    import tempfile
    from rsoxr_harness.__main__ import main
    from rsoxr_harness.analysis import param_table
    d = tempfile.mkdtemp(prefix="rsoxr_optics_ex_")
    try:
        p0 = make_synthetic_project(d, energies=tuple(np.arange(282.0, 289.5, 1.0)))
        _optics_peak_model(p0)
        p0.add_model(_optics_exact_recipe("OX"))
        b = p0.build_global("OX")
        truth = {"Film - c:scale": 1.12, "Film - dh:p1": 0.6, "Film - pos:p1": 0.7, "Film - fw:p1": 0.25,
                 "Film - dh:p2": -0.3, "Film - pos:p2": 0.0, "Film - fw:p2": 0.0}
        for sp in b["shared_params"].values():
            sp.value = truth[sp.name]
        for o in b["objectives"]:
            for q in o.parameters.flattened():
                if q.name == "Film - thick":
                    q.value = 252.0
                if q.name == "SiO2 - thick":
                    q.value = 14.0
        data_dir = p0.cfg["data"]["folder"]
        for e, o in zip(b["energy_list"], b["objectives"]):
            r = o.model(o.data.x)
            f = glob.glob(os.path.join(data_dir, f"*{e:.1f}eV*"))[0]
            np.savetxt(f, np.column_stack([o.data.x, r, 0.03 * r]))
        p = FitProject.create(os.path.join(d, "proj2"), "Synth", data_dir, file_type="all")
        for n in ("Film", "Si", "SiO2"):
            p.add_material(n, source=p0.material(n))
        p.cfg["nexafs_models"] = p0.cfg["nexafs_models"]
        p.save()
        p.add_model(_optics_exact_recipe("OX"))
        assert main(["run", "fit", "-p", p.path, "--models", "OX", "--cpu", "--popsize", "128",
                     "--gens", "600", "--tol", "0"]) == 0
        pt = param_table(p.h5_path, "Synth", ["OX"])
        for n in truth:
            vals = pt[pt.param == n].value
            assert len(vals) == 8 and np.allclose(vals, vals.iloc[0]), n
        got = lambda n: float(pt[pt.param == n].value.iloc[0])
        assert abs(got("Film - pos:p1") - 0.7) < 0.15, got("Film - pos:p1")
        assert abs(got("Film - fw:p1") - 0.25) < 0.15
        assert abs(got("Film - c:scale") - 1.12) < 0.03
        assert abs(got("Film - thick") - 252.0) < 3.0
        sld = pt[pt.param == "Film - sld"].value
        assert sld.nunique() == 8
        from rsoxr_harness.project import load_best
        assert len(load_best(p, "OX")["objectives"]) == 8                 # rebuilt chi2 reproduces the stored one
        assert main(["show", "-p", p.path, "OX"]) in (0, None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_optics_effective_peaks_and_escan_guard():
    from rsoxr_harness import optics as OPT
    p = synthetic()
    _optics_peak_model(p)
    r = _optics_recipe()
    eff = OPT.effective_peaks(p, r, {"Film - c:scale": 1.1, "Film - dh:p1": 0.4, "Film - dmu:p1": 0.3,
                                      "Film - dw:p1": -0.1})
    row = eff["Film"]["p1"]
    assert np.isclose(row["height"], 1.1 * 2.0 + 0.4)
    assert np.isclose(row["dmu"], 0.3 / row["height"]) and np.isclose(row["dwidth"], -0.1 / row["height"])
    assert not row["at_limit"]
    big = OPT.effective_peaks(p, r, {"Film - dh:p1": -1.0, "Film - dmu:p1": 0.6})      # small peak, big shift
    assert big["Film"]["p1"]["at_limit"]
    assert "p1" in OPT.format_effective(eff)
    assert OPT.tangent_error(285.5, 1.5, 0.2, 0.15) < 0.06 and OPT.tangent_error(285.5, 1.5, 0.0, 0.0) == 0.0
    from rsoxr_harness.escan import Problem, EscanSpec
    p.add_model(_optics_recipe("OE"), overwrite=True)
    sp = EscanSpec(name="x", model="OE", scans=["nofile.dat"], kk=[{"layer": "Film", "formula": "C8H8", "density": 1.05}])
    _raises(ValueError, Problem, p, sp)
    p.remove_model("OE")


def test_escan_kk_response_fast_matches_per_node():
    """Fast KK response (kkcalc fork's grid-only matrix + cached per-formula offsets) reproduces the per-node
    transform path; a second density needs no kkcalc transform; legacy mode and fallbacks still work."""
    try:
        import kkcalc.kk_response  # noqa: F401
    except ImportError:
        print("      (skipped: kkcalc fork not installed)")
        return
    import rsoxr_harness.escan as X
    import rsoxr_harness.kkresponse as KRSP
    rng = np.random.default_rng(0)
    inner = np.unique(np.round(np.sort(rng.uniform(266.0, 324.0, 60)), 3))
    E = np.concatenate([[260.0], inner, [330.0]])
    win = [260.0, 330.0]
    x_seed = 0.5 + np.exp(-((E - 285.0) / 3.0) ** 2)
    orig, calls = KRSP._kk_call, {"n": 0}

    def counted(a):
        calls["n"] += 1
        return orig(a)
    KRSP._kk_call = counted
    tmp = tempfile.mkdtemp()
    old_env = os.environ.get("REFLTOOLS_KK_RESPONSE")
    try:
        got = {}
        for rho in (1.05, 1.4):
            calls["n"] = 0
            out, path = X.kk_response(tmp, E, x_seed, "C8H8", rho, win, log=lambda *_: None)
            got[rho] = (out, calls["n"])
            assert os.path.exists(path)
        assert got[1.05][1] == 4 and got[1.4][1] == 0, (got[1.05][1], got[1.4][1])   # offsets cached per formula+grid
        assert len([f for f in os.listdir(tmp) if f.startswith("kkgrid_")]) == 1
        os.environ["REFLTOOLS_KK_RESPONSE"] = "legacy"
        for rho in (1.05, 1.4):
            leg, _ = X.kk_response(tempfile.mkdtemp(), E, x_seed, "C8H8", rho, win, workers=2, log=lambda *_: None)
            for k in ("x0", "s0", "i0", "M", "N"):
                d = np.abs(got[rho][0][k] - leg[k]).max()
                assert d < 2e-8, (rho, k, d)
    finally:
        KRSP._kk_call = orig
        if old_env is None:
            os.environ.pop("REFLTOOLS_KK_RESPONSE", None)
        else:
            os.environ["REFLTOOLS_KK_RESPONSE"] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


def _run_all():
    tests = [(n, f) for n, f in globals().items()
             if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception:
            failed += 1
            print(f"FAIL  {n}")
            traceback.print_exc()
    if "dir" in _TMP:
        shutil.rmtree(_TMP["dir"], ignore_errors=True)
    if "fast_dir" in _TMP:
        shutil.rmtree(_TMP["fast_dir"], ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
