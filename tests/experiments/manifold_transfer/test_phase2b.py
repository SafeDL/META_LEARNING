"""One bounded smoke subprocess. No native execution, training or full shard in local tests."""
from collections import Counter
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pytest
import torch
from experiments.manifold_transfer import phase2b_colab as cli, phase2b_summary as stats
from experiments.manifold_transfer.phase2b_inputs import (
    ADS, BANKS, G, INTERNAL, M, SEEDS, coverage, read, refs, runner, sha256_file,
)

r, n, a = cli.rq, cli.natural, cli.stage
BLOCK = """
import runpy, sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in ('gym','gymnasium','metadrive','highway_env','torch_geometric'):
            raise RuntimeError('blocked '+fullname)
sys.meta_path.insert(0,Block())
sys.argv[0] = 'experiments/manifold_transfer/phase2b_colab.py'
runpy.run_path(sys.argv[0], run_name='__main__')
"""


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    path = tmp_path_factory.mktemp("phase2b_smoke")
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", BLOCK, "smoke", "--out-dir", str(path)],
                   check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    result = {}
    for prefix in cli.SUITES:
        payload = read(path/prefix/f"shard_{prefix}_smoke.json.gz")
        audit = read(path/prefix/"audit.json")
        assert audit["check_metrics"] and "paid_feedback_hash" not in audit
        assert payload["nonfinite"] == payload["new_physical_calls"] == 0
        assert 0 <= audit["max_error"] == payload["max_error"] < 1e-12
        assert runner.feedback(dict(audit=audit, payload=payload)) == payload["paid_feedback_hash"]
        result[prefix] = payload
    return result


def test_manifest():
    plan = read(cli.MANIFEST)
    assert plan["experiment"] == cli.EXP and plan["mount_base"] == "history+targets"
    assert plan["base_coverage_verified"] and all(plan[k] == v for k,v in coverage().items())
    ids, specs = runner.plan(plan, "0/1")
    assert all(runner.check_id(s) == s for s in ids)
    assert Counter(s[:3] for s in ids) == plan["shard_counts"]
    assert all(10 <= s["est_minutes"] <= 25 for s in specs)
    assert round(sum(s["est_minutes"] for s in specs), 2) == plan["estimated_total_minutes_8core"]
    jobs = {}
    for prefix in cli.SUITES:
        jobs[prefix] = []
        for spec, units in cli.schedule(prefix):
            assert spec in specs and runner.digest(units) == plan["job_sha256"][spec["id"]]
            jobs[prefix].extend(units)
        assert len(set(map(runner.digest, jobs[prefix]))) == len(jobs[prefix])
    assert Counter(j["cohort"] for j in jobs["u1r"]) == dict(full=370, mismatch=370, gmm=240)
    assert Counter(j["cohort"] for j in jobs["p21"]) == dict(HDR=6, m4=48, m6=48, D3=24)
    assert Counter(j["cohort"] for j in jobs["p22"]) == {
        "registered":108*6, "rank":18*4, "activation":1, r.SUPPLEMENT:18*5*13}
    assert all(j["seed"] in SEEDS for j in jobs["p22"] if j["cohort"] == r.SUPPLEMENT)
    assert set(r.ALL) == {j["arm"] for j in jobs["p22"] if j["cohort"] == r.SUPPLEMENT}


def test_actual_channels_and_tampering(samples):
    for prefix, data in samples.items():
        runner.check_metrics(data, False)
        assert (data.get("binary_only") is True) == (prefix != "p22")
        ledger, = data["query_ledger"]
        if prefix == "p22":
            assert ledger["HyperBO"]["channel"] == "continuous" and len(ledger["HyperBO"]["rss_margin"]) == 24
        arm = next(v for v in ledger.values() if v["channel"] == "binary_only")
        arm["rss_margin"] = None
        with pytest.raises(ValueError, match="Binary RSS leakage"):
            runner.check_metrics(data, False)
        del arm["rss_margin"]
        jobs = [x["job"] for x in data["rows"]]
        arm["labels"][0] = not arm["labels"][0]
        with pytest.raises(ValueError, match="ledger drift"):
            cli.checked_data(data, prefix, data["id"], jobs, True)
        arm["labels"][0] = not arm["labels"][0]
        _, peak = cli.checked_data(data, prefix, data["id"], jobs, True)
        assert peak < 1e-12


def test_duplicates_and_activation(samples):
    ledger, = samples["u1r"]["query_ledger"]
    result = samples["u1r"]["rows"][0]["result"]
    assert result["stage"] == a.STAGE and result["u1_v2_sha256"] == sha256_file(Path(a.u1.__file__))
    assert result["anchor"]["identical_order"] and result["anchor"]["agrees"]
    assert [v["D10"] for v in result["copies"]] == [1.,1.]
    for name in ("copy_124","copy_411"):
        for key in ("indices", "trace", "queries"):
            assert ledger[name][key] == ledger[a.U1][key]
    assert r.activation()["counts"] == [90,5,4,3]


def test_summary_and_guard(tmp_path, samples):
    with a.isolated():
        with pytest.raises(PermissionError):
            read(M/"calibration_frozen.json")
    rows = samples["u1r"]["rows"]
    path = cli.save_summary("u1r", rows, tmp_path/"results/manifold_transfer/p0_upgrade", {}, 0., True)
    data = read(path)
    assert data["paired_max_error"] < 1e-12 and data["groups"]["full"]["tasks"] == 1
    with pytest.raises(FileExistsError):
        cli.write_new(path, {"modified":True})
    x = [dict(ads=g, scene=s, seed=seed, arms={"a":{"aurc":z}, "b":{"aurc":0.}})
         for g,s,z in [("A","P",.1),("A","Q",.3),("B","P",-.4),("C","Z",.7)] for seed in SEEDS]
    v = stats.contrast(x, "a", "b", "aurc")
    d = np.array([.2,-.4,.7])
    assert abs(v["delta"]-d.mean()) < 1e-12 and v["max_error"] < 1e-12
    assert v["p"] == np.mean([abs(d@signs) >= abs(d.sum())-1e-12 for signs in product([-1,1], repeat=3)])
    assert v["wtl"] == [3,0,1] and v["block_wtl"] == [2,0,1]


def test_sealed_interfaces():
    for name in ("full", "mismatch", "gmm"):
        for (scene, ads, _), group in refs(name).items():
            lib = group[11].get("library", "B")
            size = 2000 if lib == "A" else 1200
            assert all(g["initial"] == a.initial_indices(size,20,s) for s,g in group.items())
            if name == "gmm":
                path = G/"models"/scene/"m6/joint/target_kernel.pt"
                assert ads in ADS.values() and stage_names(path) == a.registration()["history"]
            if name == "mismatch":
                path = M/"mismatch/models"/scene/group[11]["removed"]/"target_kernel.pt"
                assert stage_names(path) == group[11]["sources"]
    for scene, (i, expected) in n.PAIRS.items():
        rows = a.registration()["plans"][scene]["target"]["cases"]
        assert n.envelope(scene, np.array([c["row"][1:] for c in rows]))["inside"] == expected
        domain = a.Domain.from_dict(a.frozen(BANKS[i]/"models/joint/target_kernel.pt")[2]["parameter_definition"])
        assert len(domain.bounds) == 6
    assert all(group[s]["initial"] == a.initial_indices(1200,20,s) for group in refs("B").values() for s in SEEDS)


def stage_names(path):
    return list(a.frozen(path)[2]["history_fingerprints"])


def test_balanced_and_distances():
    _, history, _ = a.natural(n.gmm.SCP)
    four, left = n.balanced(history, 4)
    six, right = n.balanced(history, 6)
    assert len(four)==4 and len(six)==6
    assert left["records"] == right["records"] == 2400
    assert left["unique_cases"] == right["unique_cases"] == 600
    assert left["shared_cases_sha256"] == right["shared_cases_sha256"]
    x = np.arange(120).reshape(20,6)
    assert n.divergence(x,x)["multi_rbf_mmd"] == 0
    assert n.divergence(x,x)["energy"] == 0


def test_rank_cap_and_exact_update():
    # One numerical update at the boundary, on a toy history-free model.
    x = np.random.default_rng(0).normal(size=(205, 4))
    base = a.StandardizedJointKernel(4).double().eval().requires_grad_(False)
    model = a.Model(base, x, a.u1.empty_sources(len(x)))
    model.initial = torch.zeros((2, 200), dtype=torch.double)
    w = torch.tensor([.5,.5], dtype=torch.double)
    args = (model, list(range(201)), [i%7 == 0 for i in range(201)], w,
            dict(probability=.1), torch.arange(201, 205))
    for rank in r.RANKS:
        backend = r.Backend(rank, True)
        m, v = backend.predict(*args)
        assert backend.info()["effective_ranks"] == [[201, min(rank,200)]]
        assert r.scaling.RANK == 160 and torch.isfinite(m+v).all()
    theta = model.params().detach().clone()
    m, v = r.Backend().predict(*args)
    assert torch.equal(theta, model.params()) and torch.isfinite(m+v).all()


def test_registered_and_supplement_stops():
    y = np.zeros(600, bool)
    y[::10] = True
    idx = list(range(531))
    entry = dict(indices=idx, labels=y[idx].tolist(), max_error=0.)
    out = r.metrics(entry, y, y.copy())
    assert out["paid"] == out["q90"] == 531 and out["R_new"] is None
    assert out["R_retained"][-1] == .9
    with pytest.raises(ValueError, match="stopping"):
        r.metrics(dict(entry, indices=idx[:-1]), y, y.copy())


def test_registry_local_controls():
    path = M/"p0_upgrade/p0_1_matched_controls/summary.json.gz"
    if not path.is_file():
        pytest.skip("Optional local controls absent")
    controls = read(path)["rows"]
    items = []
    for c in controls:
        scene, cohort = c["scene"], c["cohort"]
        ads = c["ads"] if cohort == "gmm" else INTERNAL[c["ads"]]
        ref = refs(cohort)[scene,ads,""][c["seed"]]
        result = dict(arms={a.OURS:c["methods"]["Ours"]}, library=c["library"],
                      sources=c["sources"], anchor=dict(agrees=True), model=c["model"],
                      sealed_hash=ref.get("anchor_hash",c["hashes"]["Ours"]))
        items.append(dict(job=dict(scene=scene,cohort=cohort,ads=ads,seed=c["seed"]), result=result))
    groups = stats.stage_report(items)["groups"]
    assert all(v["max_error"] < 1e-12 for g in groups.values() for v in g["pairs"])


def test_rq2_metrics_diff_and_impl_pin(samples):
    base = dict(total=10, q90=None, censored=1, paid=500, hits100=4, nll20=.5614374802743676,
                R_new=[.5, 1.], flag=True)
    assert stats.metrics_diff(base, dict(base)) == 0.
    tiny = dict(base, nll20=.5614374802743675)
    assert 0 < stats.metrics_diff(base, tiny) < 1e-15
    assert stats.metrics_diff(base, dict(base, nll20=base["nll20"]+1e-9)) >= stats.TOL
    bad = [dict(base, hits100=5), dict(base, q90=1), dict(base, censored=True), dict(base, flag=1),
           dict(base, R_new=[.5]), dict(base, R_new=[.5, 1., 1.]), {k: v for k, v in base.items() if k != "paid"},
           dict(base, extra=1), dict(base, paid=500.)]
    for other in bad:
        with pytest.raises(ValueError, match="RQ2 count"):
            stats.metrics_diff(base, other)
    data = samples["p22"]
    jobs = [x["job"] for x in data["rows"]]
    with pytest.raises(ValueError, match="Source drift"):
        cli.checked_data(data, "p22", data["id"], jobs, True, expected_impl_sha256="0"*64)
