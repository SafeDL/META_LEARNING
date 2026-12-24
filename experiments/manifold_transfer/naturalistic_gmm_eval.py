"""Replay sealed naturalistic trials. Run as a module with cpu, cuda or test.

Only the evaluator loads trials. Each selector batch is spawned with an explicit
public input list and uses a separate QueryLedger per arm and protocol.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from time import perf_counter, time


def selector_io(event, args):
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).casefold().replace("\\", "/")
        if {"results", "natural_dataset"}.intersection(path.split("/")):
            raise PermissionError(path)


if __name__ == "__mp_main__":
    sys.addaudithook(selector_io)


import numpy as np
import torch

from experiments.costs import measure_resources
from experiments.low_rate import selection as controls
from experiments.parallel import initialize_worker
from experiments.query import run_isolated
from experiments.resume import paid_feedback_hash
from experiments.storage import compact_feedback, read_json, sha256_file, write_json
from testing_methods.baselines.response_baselines import standardized_gp
from testing_methods.baselines.scenario_fuzz import model as graph
from testing_methods.history_transfer.joint_likelihood import MarginScale

from . import ledger, study_audit, study_replay
from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_bank as bank
from . import naturalistic_gmm_models as models
from .banks import discovery
from .calibrate import cluster_recall, clusters
from .evaluate import frozen, oracle_aurc
from .expansion_replay import Ledgers
from .folds import SEEDS
from .statistics import endpoints

ANCHOR = "05755dd67dbec6cf14c5da093aed877fb79da63dc682ed6b4da9f2f27057001a"
PAID = gmm.OUT / "paid"
BUDGET = 180
CPU = 15
CUDA = 1
PUBLISHED = ("huang_bo_rf", "atslg", "scenario_fuzz")
TRANSFER = ("hyperbo", "rgpe_mean")
ENGINEERING = ("gp50", "strict", "pooled", "static", "random")
ABLATIONS = ("no_offline_rss", "flat_uniform", "full_var_lq", "prob_ucb", "latent_greedy")
SUBSET = ("manifold_m4", "hyperbo_m4", "atslg_m4", "rgpe_mean_m4")
MAIN = ("manifold", *PUBLISHED, *TRANSFER, *ENGINEERING, *ABLATIONS, *SUBSET)
COLD = ("manifold", "huang_bo_rf", "hyperbo", "atslg", "rgpe_mean", "gp50", "strict",
        "no_offline_rss", "random")
FIXED = ("gp50", "strict", "rgpe_mean", "rgpe_mean_m4", "static", "scenario_fuzz", "pooled")
PROTOCOLS = dict(discovery=MAIN, cold_start=COLD, prediction=FIXED)
MANIFOLD = ("manifold", *ABLATIONS, "manifold_m4")
COUNTS = (20, 50, 100)


def check_lock():
    digest, cfg = frozen()
    assert digest == ANCHOR and cfg.w0 == cfg.share_target == (.5, .25, .25)
    assert (cfg.k, cfg.acquisition, cfg.kappa) == (4, "reducible_lq", .5)
    assert SEEDS == [11, 23, 37, 53, 71]
    return cfg


def load_models(reg, scene, subset, summary, cases):
    root = models.MODELS / scene / subset
    history = models.archives(reg, scene, subset)
    assert models.matches_protocol(read_json(root / "registration.json"), models.protocol(reg, history, subset))
    info = summary["scenes"][scene][subset]["models"]
    base, sources, receipt = models.branch(root, "joint", history, cases, False)
    assert receipt == info["joint"]
    scale = MarginScale(**receipt["margin_scale"])
    pooled = (np.concatenate([a.x for a in history]), np.concatenate([a.collision for a in history]),
              scale.transform(np.concatenate([a.continuous_margin for a in history])))
    priors = {}
    for name in models.ARMS:
        path = root / f"{name}.pt"
        digest = sha256_file(path)
        assert digest == info[name]["model"]
        priors[name] = (digest, torch.load(path, map_location="cpu", weights_only=True))
    assert sha256_file(root / "rgpe.json.gz") == info["cache"]["rgpe"]
    loaded = dict(base=base, sources=sources, scale=scale, pooled=pooled, priors=priors,
                  fitted_history=models.load_rgpe(root))
    if subset == "m6":
        binary, prior, saved = models.branch(root, "collision", history, cases, False)
        assert saved == info["collision"]
        loaded["collision"] = dict(base=binary, sources=prior)
        assert sha256_file(root / "static.json.gz") == info["cache"]["static"]
        loaded["static"] = np.asarray(read_json(root / "static.json.gz")["probabilities"])
        folder = root / "scenario_fuzz"
        assert sha256_file(folder / "risk.pt") == info["scenario_fuzz"]["model"]
        assert sha256_file(folder / "routes.json.gz") == info["scenario_fuzz"]["routes"]
        classifier, state = graph.load(folder / "risk.pt")
        loaded["scenario_fuzz"] = dict(classifier=classifier, routes=reg["plans"][scene]["routes"],
                                       definition=state["graph_definition"], graph_fn=models.naturalistic_graph)
    return loaded, history


def tasks():
    check_lock()
    reg, summary, offline = map(read_json, (bank.REG, bank.SUMMARY, models.SUMMARY))
    token = sha256_file(bank.REG)
    assert token == summary["registration_sha256"] == offline["bank"]
    assert reg["targets"] == list(bank.TARGETS) and offline["new_physical_calls"] == 0
    bindings = dict(bank=token, models=sha256_file(models.SUMMARY), calibration=ANCHOR)
    for scene in gmm.SCENES:
        domain, cases = models.public(reg, scene, "target")
        full, history = load_models(reg, scene, "m6", offline, cases)
        subset, _ = load_models(reg, scene, "m4", offline, cases)
        for ads in bank.TARGETS:
            folder = bank.BANKS / scene / "target" / ads
            info = summary["scenes"][scene][ads]
            assert info == read_json(folder / "resources.json")
            digest = sha256_file(folder / "trials.json.gz")
            assert digest == info["trials_sha256"]
            rows = read_json(folder / "trials.json.gz")
            plan = reg["plans"][scene]["target"]["cases"]
            for i, (row, case) in enumerate(zip(rows, plan, strict=True)):
                bank.check_trial(row, token, scene, "target", ads, i, case)
                row["quality"] = row.get("driving_quality")
                assert row["collision"] == (row["quality"] is None)
            task = discovery("B", scene, ads, cases, domain, rows, full["base"], full["sources"], history)
            assert task["labels"].sum() == info["collisions"]
            groups = clusters(task["x"], task["labels"], task["support"]["radius"])
            off = sum(r["offroad"] and not r["collision"] for r in rows)
            identity = dict(bindings, scene=scene, ads=ads, trials=digest)
            yield dict(task, **full, subset=subset, groups=groups, identity=identity, offroad=off)


@measure_resources
def random_order(oracle, order, t0):
    queries = []
    for t, i in enumerate(order, 1):
        feedback = oracle.query(i, purpose="initial" if t <= t0 else "target")
        queries.append(dict(index=i, query=t, feedback=feedback.to_dict(), selection_s=0., adaptation_s=0.))
    return dict(selected_indices=order, queries=queries)


def public_call(task, arm, mode, order, seed):
    name = arm.removesuffix("_m4")
    if arm != name:
        task = {**task, **task["subset"]}
    fixed = mode == "prediction"
    budget = 100 if fixed else BUDGET
    initial = order[:5 if mode == "cold_start" else 20]
    cases, domain = task["cases"], task["domain"]
    if name == "random":
        return random_order, dict(order=order[:budget], t0=len(initial)), "binary"
    if name in ("static", "scenario_fuzz"):
        inputs = dict(probabilities=task[name]) if name == "static" else task[name]
        return controls.select, dict(candidates=cases, domain=domain, arm=name, mode=mode,
                                     inputs=inputs, seed=seed), name
    if name == "pooled":
        args = dict(candidates=cases, domain=domain, initial_indices=initial, budget=budget,
                    pretrained=task["base"], margin_scale=task["scale"], history=task["pooled"],
                    lambda_r=.1, device="cuda", snapshot_counts=COUNTS if fixed else (),
                    query_order=order[:budget] if fixed else None)
        return standardized_gp.select, args, "pooled"
    selector, args, rss = study_replay.inputs(task, name, initial, budget, seed)
    if fixed:
        assert name in ("strict", "gp50", "rgpe_mean")
        args.update(query_order=order[:budget], snapshot_counts=COUNTS)
    return selector, args, "strict" if rss else "binary"


def group_for(mode, arm):
    if arm.startswith("pooled"):
        return arm
    if arm in ("gp50", "strict"):
        return "adaptation"
    if arm == "scenario_fuzz":
        return "graph"
    return "search"


def specs(task, seed, group):
    order = np.random.default_rng(seed).permutation(1200).tolist()
    for mode, roster in PROTOCOLS.items():
        for arm in roster:
            if group_for(mode, arm) != group:
                continue
            call = public_call(task, arm, mode, order, seed)
            spec = dict(task["identity"], seed=seed, mode=mode, arm=arm, feedback=call[2],
                        initial=order[:5 if mode == "cold_start" else 20],
                        budget=100 if mode == "prediction" else BUDGET)
            yield (mode, arm), (None, spec, call)


def path_for(task, seed, group):
    return PAID / task["scene"] / task["ads"] / str(seed) / (group + ".json.gz")


def isolated(oracle, calls):
    sys.addaudithook(selector_io)
    return study_replay.batch(oracle, calls)


def verify(data, account, spec, public):
    result = study_replay.verify(data, account, spec["initial"], spec)
    idx = result["selected_indices"]
    if spec["mode"] == "prediction" or spec["arm"] == "random":
        assert idx == np.random.default_rng(spec["seed"]).permutation(1200).tolist()[:spec["budget"]]
    if spec["feedback"] == "binary":
        assert all("rss_margin" not in r["feedback"]["safety"] for r in result["queries"])
    if spec["arm"].startswith("pooled"):
        assert result["resources"]["device"] == "cuda"
    if spec["arm"] not in MANIFOLD:
        return 0.
    # The locked ledger knows latent scores only. Check the actual probability
    # acquisition first, then audit the same recurrence with its greedy center.
    extra = 0.
    if spec["arm"] == "prob_ucb":
        extra = study_audit.intervention(result, public)
        result = dict(result, queries=[dict(q, score=q["center"]) for q in result["queries"]])
        public = dict(public, cfg=replace(public["cfg"], acquisition="greedy", kappa=0.))
    error = ledger.audit(result, data["query_ledger"], account.candidates, account.execute, public)
    assert 0 <= max(error, extra) < 1e-9
    return max(error, extra)


def launch(task, seed, group):
    path = path_for(task, seed, group)
    if path.exists():
        return
    start = time()
    jobs = dict(specs(task, seed, group))
    transport = Ledgers(task, jobs.values())
    calls = [call[:2] for _, _, call in jobs.values()]
    result = run_isolated(isolated, dict(calls=calls), transport)
    saved = []
    for (_, spec, call), row, account in zip(jobs.values(), result["rows"], transport.ledgers, strict=True):
        records = compact_feedback(account.records)
        row["queries"] = compact_feedback(row["queries"])
        data = dict(specification=spec, result=row, query_ledger=records,
                    paid_feedback_hash=paid_feedback_hash(records), new_physical_calls=0)
        data["error"] = verify(data, account, spec, call[1])
        saved.append(data)
    write_json(path, dict(started=start, ended=time(), ledgers=saved))
    print(group, task["scene"], task["ads"], seed, round(time() - start, 1), flush=True)


def run(device):
    initialize_worker()
    groups = ("search", "graph", "adaptation") if device == "cpu" else ("pooled",)
    workers = CPU if device == "cpu" else CUDA
    if device == "cuda":
        assert torch.cuda.is_available() and "4090 D" in torch.cuda.get_device_name()
    with ThreadPoolExecutor(workers) as pool:
        work = list(tasks())
        jobs = [pool.submit(launch, task, seed, group)
                for group in groups for task in work for seed in SEEDS]
        try:
            for job in as_completed(jobs):
                job.result()
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    check_lock()


TEST = PAID / "held_out.json.gz"


def test_observations(groups):
    """Reconstruct simultaneous triplets only on withheld recordings."""
    data, _ = gmm.highd(groups["highD"])
    with np.load(gmm.NATURAL / "observations.npz") as archive:
        cached = {k: archive[k] for k in ("Merging", "passer")}
    for values in cached.values():
        gmm.check_rows(groups["exiD"], "exiD", values)
    for domain in ("exiD", "inD", "rounD"):
        parts = []
        for i in sorted(groups[domain][2]):
            reference = {k: a[a[:, 0] == i] for k, a in cached.items()} if domain == "exiD" else None
            obs, _ = gmm.simultaneous(domain, i, groups[domain], reference)
            parts.append(obs)
        for scene in parts[0]:
            data[scene] = np.vstack([part[scene] for part in parts])
    for scene, values in data.items():
        domain = scene.split("_")[0]
        mask = gmm.check_rows(groups[domain], domain, values) == 2
        yield scene, values[mask]


def fit_test():
    """Fit an independent evaluator in observed units, with the registered component count."""
    initialize_worker()
    check_lock()
    stored = read_json(gmm.MODELS)
    groups = read_json(gmm.NATURAL / "recordings.json")
    assert groups == stored["recordings"] and gmm.REG_COVAR == .05 ** 2
    started = perf_counter()
    fitted = {}
    for scene, data in test_observations(groups):
        ref = stored["models"][scene]
        ids = np.unique(data[:, 0]).astype(int).tolist()
        assert ids == ref["observed_recordings"][2] and len(data) == ref["samples"][2]
        assert np.all(data[:, 1] == 2)
        x = data[:, 2:]
        center, scale = x.mean(0), x.std(0)
        assert x.shape[1] == 6 and min(scale) > 0
        mixture = gmm.fit_em((x - center) / scale, ref["components"])
        mixture.update(center=center.tolist(), scale=scale.tolist(), n=len(x), recordings=ids,
                       components=ref["components"], speed_range=ref["speed_range"],
                       fields=["ego_speed_mps", *ref["fields"][1:]] if ref["speed_range"] else ref["fields"],
                       box95=np.quantile(x, [.025, .975], axis=0).tolist(),
                       box99=np.quantile(x, [.005, .995], axis=0).tolist())
        mixture["fit_ll"] = gmm.likelihood(x, mixture)
        fitted[scene] = mixture
        print(scene, len(x), ids, mixture["fit_ll"], flush=True)
    assert set(fitted) == set(gmm.SCENES)
    write_json(TEST, dict(models=fitted, split=2, seed=202, reg_covar=gmm.REG_COVAR,
                          source=sha256_file(gmm.MODELS), wall_s=perf_counter() - started,
                          recordings={k: v[2] for k, v in groups.items()}, new_physical_calls=0))


def read_batch(task, seed, group, files=None):
    path = path_for(task, seed, group)
    data = read_json(path)
    if files is not None:
        files[group] = dict(sha256=sha256_file(path), started=data["started"], ended=data["ended"])
    jobs = dict(specs(task, seed, group))
    accounts = Ledgers(task, jobs.values()).ledgers
    for ((mode, arm), (_, spec, call)), account, receipt in zip(
            jobs.items(), accounts, data["ledgers"], strict=True):
        error = verify(receipt, account, spec, call[1])
        assert error == receipt["error"]
        yield mode, arm, receipt


def outcome(task, idx, t0):
    """Include the paid prefix in C and Q. Average recall over t0+1,...,180."""
    y = task["labels"]
    values, error = endpoints(idx, y, task["outside"])
    curve = y[idx].cumsum()
    n = values["total"]
    assert len(idx) == BUDGET and t0 in (5, 20)
    if n and t0 == 5:
        values["aurc"] = float(curve[t0:].mean() / n)
        area = sum(BUDGET - max(t0, i) for i in np.flatnonzero(y[idx]))
        error = max(error, abs(values["aurc"] - area / (n * (BUDGET - t0))))
    ceiling = oracle_aurc(n, BUDGET, t0)
    values.update(aurc_max=ceiling, efficiency=values["aurc"] / ceiling if n else None,
                  cluster100=cluster_recall(task["groups"], idx))
    for k in (10, 20, 50, 100, 180):
        values[f"hits{k}"] = int(curve[k - 1])
    for k in (50, 90):
        reached = values[f"reach{k}"]
        values[f"censor{k}"] = 1 - reached if n else None
        values[f"restricted{k}"] = (values[f"q{k}"] or BUDGET) if n else None
    if not n:
        assert all(values[k] is None for k in ("aurc", "efficiency", "r100", "uu100", "cluster100"))
    assert error < 1e-9
    return values, curve, float(error)


def measure(task, seed):
    order = np.random.default_rng(seed).permutation(1200).tolist()
    labels = task["labels"]
    records = {mode: {} for mode in PROTOCOLS}
    files = {}
    for group in ("search", "adaptation", "graph", "pooled"):
        for mode, arm, receipt in read_batch(task, seed, group, files):
            assert arm not in records[mode]
            records[mode][arm] = receipt
    assert all(set(records[m]) == set(roster) for m, roster in PROTOCOLS.items())
    shared = dict(scene=task["scene"], ads=gmm.ADS[task["ads"]], version="", seed=seed,
                  total_collisions=int(labels.sum()), offroad_noncollision=task["offroad"],
                  offroad_rate=task["offroad"] / len(labels), support=task["support"],
                  clusters=len(task["groups"]), calibration=ANCHOR, new_physical_calls=0)
    rows = {}
    for mode, roster in PROTOCOLS.items():
        t0 = 5 if mode == "cold_start" else 20
        methods, hashes, errors, times, curves = {}, {}, {}, {}, {}
        for arm in roster:
            entry = records[mode][arm]
            hashes[arm] = entry["paid_feedback_hash"]
            result = entry["result"]
            idx = result["selected_indices"]
            resources, steps = ledger.costs(result, task["durations"])
            assert steps is not None
            init = result.get("model_inference_s", 0.)
            resources.update(initialization_s=init, decision_s=resources["selection_s"] + resources["adaptation_s"])
            resources["step_ms"] = 1000 * resources["decision_s"] / len(idx)
            if mode == "prediction":
                values = dict(paid=len(idx), **resources)
                for k in COUNTS:
                    fixed = ledger.fixed_metrics(result, order[:100], labels, initial=order[:k])
                    values.update({f"{key}{k}": v for key, v in fixed.items()})
                errors[arm] = 0.
            else:
                values, curves[arm], err = outcome(task, idx, t0)
                values.update(resources, selected_indices=idx, hits_at=(np.flatnonzero(labels[idx]) + 1).tolist())
                errors[arm] = max(err, entry["error"])
                times[arm] = steps
                if arm != "random":
                    source = records["prediction"][arm]["result"] if mode == "discovery" and arm in FIXED else result
                    values.update(ledger.fixed_metrics(source, order[:t0], labels, initial=order[:t0]))
                    if mode == "discovery":
                        fixed = ledger.fixed_metrics(source, order[:100], labels, initial=order[:t0])
                        values.update(nll20=fixed["nll"], brier20=fixed["brier"])
            methods[arm] = values
        if times:
            ledger.windows(methods, times, curves)
        rows[mode] = dict(shared, methods=methods, paid_feedback_hash=hashes, errors=errors,
                          error=max(errors.values()), initial=order[:t0], prefix_hits=int(labels[order[:t0]].sum()),
                          budget=100 if mode == "prediction" else BUDGET)
    for arm in FIXED:
        for key in ("nll20", "brier20"):
            assert rows["prediction"]["methods"][arm][key] == rows["discovery"]["methods"][arm][key]
    return rows, files


def evaluation():
    initialize_worker()
    rows = {mode: [] for mode in PROTOCOLS}
    files = {}
    for task in tasks():
        for seed in SEEDS:
            batch, receipts = measure(task, seed)
            for mode, row in batch.items():
                rows[mode].append(row)
            files[f"{task['scene']}/{gmm.ADS[task['ads']]}/{seed}"] = receipts
        print("Verified", task["scene"], task["ads"], flush=True)
    assert len(files) == 240
    assert len(list(PAID.rglob("*.json.gz"))) == 4 * len(files) + 1
    check_lock()
    return rows, files


def recorded_features(scene, physical, mixture):
    """Use executed speeds after any clipping. Undo the highD reference-speed map."""
    if scene not in (gmm.LVD, gmm.CUT):
        return physical
    v, gap, lead, event, offset, other = physical.T
    a, b = models.BOUNDS[scene][0]
    lower, upper = mixture["speed_range"]
    speed = lower + (v - a) * (upper - lower) / (b - a)
    return np.column_stack((speed, gap / v, 1 - lead / v, event, offset / v, other / v - 1))


def test_scores(scene, physical, mixture):
    from scipy.special import logsumexp

    x = recorded_features(scene, physical, mixture)
    z = (x - mixture["center"]) / mixture["scale"]
    terms = gmm.log_components(z, mixture["weights"], mixture["means"], mixture["covariances"])
    standardized = logsumexp(terms, axis=1)
    ll = standardized - np.log(mixture["scale"]).sum()
    assert np.isfinite(ll).all()

    def inside(box):
        lo, hi = mixture[box]
        return ((x >= lo) & (x <= hi)).all(1)

    return np.column_stack((ll, standardized, inside("box95"), inside("box99")))


def exposure(scores):
    if not len(scores):
        return dict(n=0, ll=None, standardized_ll=None, box95=None, box99=None)
    ll, standardized, p95, p99 = np.mean(scores, axis=0).tolist()
    return dict(n=len(scores), ll=ll, standardized_ll=standardized, box95=p95, box99=p99)


def wide_domain(test):
    """The T-junction has no corresponding naturalistic topology. Match the other 21 cells."""
    from experiments.low_rate.ramp_models import checked_split
    from .expansion_report import source
    from .folds import BANKS
    from .paired_reports import receipt

    extended = read_json(gmm.BASE / "platform_b_expansion.json.gz")
    assert extended["calibration"] == ANCHOR and extended["new_physical_calls"] == 0
    old = [v for v in source("evaluation.json.gz")["rows"] if v["library"] == "B"]
    old.extend(extended["rows"]["discovery"])
    assert len(old) == 26 * len(SEEDS)
    legacy = {}
    for root, scene in zip((BANKS[0], BANKS[1], BANKS[3]), (gmm.MERGE, gmm.SCP, gmm.LEFT), strict=True):
        reg = read_json(root / "registration.json")
        native = checked_split(root, "target", reg)
        points = reg["design"]["target"]["coordinates"]
        scores = test_scores(scene, np.asarray(points)[:, 1:], test["models"][scene])
        for ref in old:
            if ref["scene"] != root.name:
                continue
            name = ref["ads"]
            key = scene, gmm.ADS[name]
            if key not in legacy:
                if name in extended["admitted"]:
                    path = gmm.BASE / "platform_b_expansion/native" / root.name / name / "trials.json.gz"
                    assert sha256_file(path) == ref["digest"]
                    rows = read_json(path)
                else:
                    assert sha256_file(root / "target/trials.json.gz") == ref["digest"]
                    rows = native[name]
                assert [r["coordinate"] for r in rows] == points
                y = np.asarray([r["collision"] for r in rows], bool)
                assert y.sum() == ref["methods"]["manifold"]["total"]
                legacy[key] = dict(pool=scores[y], labels=y, hits={})
            cell = legacy[key]
            paid = read_json(receipt(ref, "manifold"))
            assert paid_feedback_hash(paid["query_ledger"]) == paid["paid_feedback_hash"]
            idx = paid["result"]["selected_indices"]
            assert idx == [q["index"] for q in paid["query_ledger"]]
            hit = [i for i in idx if cell["labels"][i]]
            assert len(hit) == ref["methods"]["manifold"]["hits"]
            cell["hits"][ref["seed"]] = scores[hit]
    assert len(legacy) == 21 and all(sorted(v["hits"]) == SEEDS for v in legacy.values())
    return legacy


def reality(rows):
    """Per-hit pooled descriptions plus same-scene, same-ADS references."""
    test = read_json(TEST)
    assert test["split"] == 2 and test["source"] == sha256_file(gmm.MODELS)
    reg = read_json(bank.REG)
    legacy = wide_domain(test)
    ids = {gmm.ADS[a]: a for a in bank.TARGETS}
    cells, pairs = {}, []
    for scene in gmm.SCENES:
        mixture = test["models"][scene]
        physical = np.asarray([c["row"][1:] for c in reg["plans"][scene]["target"]["cases"]])
        assert physical.shape == (1200, 6)
        rng = np.random.default_rng(202 + gmm.SCENES.index(scene))
        lo, hi = np.asarray(models.BOUNDS[scene]).T
        uniform = rng.uniform(lo, hi, physical.shape)
        assert len(np.unique(uniform, axis=0)) == len(uniform)
        scores = test_scores(scene, physical, mixture)
        sample = dict(candidates=scores, uniform=test_scores(scene, uniform, mixture))
        for row in rows:
            if row["scene"] != scene:
                continue
            key = scene, row["ads"]
            for arm, result in row["methods"].items():
                idx = np.asarray(result["selected_indices"])
                hit = idx[np.asarray(result["hits_at"], int) - 1]
                sample.setdefault(arm, []).append(scores[hit])
                if arm == "manifold" and key in legacy:
                    old = legacy[key]["hits"][row["seed"]]
                    sample.setdefault("matched", []).append(scores[hit])
                    sample.setdefault("wide_paid", []).append(old)
                    pairs.append(dict(ads=row["ads"], scene=scene, seed=row["seed"],
                                      methods=dict(manifold=exposure(scores[hit]), wide=exposure(old))))
            if row["seed"] == SEEDS[0]:
                path = bank.BANKS / scene / "target" / ids[row["ads"]] / "trials.json.gz"
                y = np.array([r["collision"] for r in read_json(path)], bool)
                sample.setdefault("collisions", []).append(scores[y])
                if key in legacy:
                    sample.setdefault("matched_pool", []).append(scores[y])
                    sample.setdefault("wide_pool", []).append(legacy[key]["pool"])
        cells[scene] = {k: np.vstack(v) if isinstance(v, list) else v for k, v in sample.items()}
    for arm in rows[0]["methods"]:
        assert sum(len(c[arm]) for c in cells.values()) == sum(r["methods"][arm]["hits"] for r in rows)
    keys = dict.fromkeys(k for c in cells.values() for k in c)
    pooled = {k: exposure(np.vstack([c[k] for c in cells.values() if k in c])) for k in keys}
    scenes = {s: {k: exposure(v) for k, v in c.items()} for s, c in cells.items()}
    assert len(pairs) == 21 * len(SEEDS)
    return dict(test=test, uniform_seeds={s: 202 + j for j, s in enumerate(gmm.SCENES)}, pairs=pairs,
                bounds={s: np.asarray(models.BOUNDS[s]).tolist() for s in gmm.SCENES},
                matched_cells=sorted("/".join(k) for k in legacy),
                pooled=pooled, scenes=scenes)


if __name__ == "__main__":
    if sys.argv[1] in ("cpu", "cuda"):
        run(sys.argv[1])
    elif sys.argv[1] == "test":
        fit_test()
    else:
        raise SystemExit("Choose cpu, cuda or test")
