"""Gate, collect and evaluate a matched native HighwayEnv reactive cut-in cohort."""

import multiprocessing as mp
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from dataclasses import asdict, replace
from json import dumps, loads
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock
from scipy.stats import rankdata

from controllers.highway import public_agents
from controllers.highway.catalog import BY_ID
from driving_envs.highway import collision_env
from driving_envs.highway import reactive_traffic as native_traffic
from driving_envs.highway.timing import PHYSICS_DT, timing_contract
from experiments.collection.public_ads.qualify import verify_admitted
from experiments.comparisons.diagnostics import mechanisms as diagnostics
from experiments.comparisons.diagnostics.resources import SUPPLEMENT
from experiments.comparisons.evaluation import ablation_replay, cohort_results
from experiments.comparisons.evaluation.rgpe import (
    DISCOVERY_METRICS,
    metrics_discovery,
    run_selector,
    validate_cache,
)
from experiments.comparisons.evaluation.rgpe import (
    OUTPUT as RGPE_OUTPUT,
)
from experiments.comparisons.joint_likelihood import evaluation as ev
from experiments.comparisons.joint_likelihood.highway import bank_for
from experiments.execution_events import analyze_events
from experiments.executions import (
    ExecutionBank,
    _execution_policy,
    _initialize_collection,
    execution_contract,
    require_qualified,
)
from experiments.history import model_version
from experiments.initialization import initial_indices
from experiments.paired_statistics import json_ready, paired_summary
from experiments.parallel import COLLECTION_WORKERS, METHOD_WORKERS, initialize_worker
from experiments.protocol import ROOT, episode_duration
from experiments.rss import measurement_contract, trajectory_margin
from experiments.source_registration import specification_matches
from experiments.storage import compact_result, freeze, read_json, sha256_file, write_json
from testing_methods.baselines import joint_selection, rgpe
from testing_methods.baselines.response_baselines import standardized_gp as gp
from testing_methods.baselines.static_prior import select_static
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources, raw_kernel

OUTPUT = SUPPLEMENT / "reactive_traffic"
SCENE = "cut_in_onset"
TARGETS = ("online_mc_ppo", "target_linear_mpc", "target_ppo", "social_attention_ddqn")
PUBLIC = ("online_mc_ppo", "social_attention_ddqn")
METHODS = ("joint", "joint_greedy", gp.POOLED, gp.TARGET, "rgpe_mean", "random")
PILOT = 200
PARAMETERS = (
    {"settle_time_s": 0.0, "guard_gap_scale": 1.0},
    {"settle_time_s": 0.25, "guard_gap_scale": 1.1},
    {"settle_time_s": 0.5, "guard_gap_scale": 1.2},
)


def qualification(target):
    if target in PUBLIC:
        verify_admitted(target)
        path = ROOT / "results/public_ads/qualification" / target / "acceptance.json"
    else:
        path = ROOT / require_qualified(BY_ID[target])
    return {"file": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)}


def verify_paired_controller(target, original):
    recorded = original.manifest["contract"]
    if target not in PUBLIC:
        current = execution_contract(BY_ID[target], kind=SCENE)
        if not specification_matches(recorded, current):
            raise ValueError(f"The scripted and reactive controller contracts differ for {target}")
        return recorded
    current = public_agents.runtime_contract(target)
    recorded = recorded["public_ads"]
    if not specification_matches(recorded, current):
        raise ValueError(f"The scripted and reactive public ADS contracts differ for {target}")
    return {"scripted": recorded, "reactive": current}


def physical_call(target, case, index, destination, seed, parameters):
    started = perf_counter()
    policy = public_agents.create(target) if target in PUBLIC else _execution_policy(target)
    result = native_traffic.execute(
        policy, case, environment_seed=seed, duration_s=episode_duration(SCENE), **parameters
    )
    trajectory = result.trajectory
    times = np.asarray([row["time_s"] for row in trajectory])
    if (not len(times) or not np.allclose(times, np.arange(len(times)) * PHYSICS_DT, atol=1e-9, rtol=0)
            or bool(trajectory[-1]["collision"]) != result.feedback.collision):
        raise ValueError(f"Native timing or collision measurement contract failed at {target}/{case.scenario_id}")
    geometry = np.array([[a[k] for k in ("x", "y", "speed", "heading")]
                         for frame in trajectory for a in frame["actors"]])
    margin = trajectory_margin(trajectory)["minimum_margin"]
    if not np.isfinite(geometry).all() or not np.isfinite(margin):
        raise FloatingPointError(f"Nonfinite native state or RSS at {target}/{case.scenario_id}")
    feedback = replace(result.feedback, safety=replace(result.feedback.safety, rss_margin=margin),
                       rss_contract=measurement_contract())
    background = sorted({tuple(pair) for row in trajectory for pair in row["native_background_collisions"]})
    out = destination / "executions" / f"{index:06d}.json.gz"
    stats = {"index": index, "wall_s": perf_counter() - started, "execution_s": feedback.execution_s,
             "simulated_s": float(times[-1]), "collision": feedback.collision,
             "native_background_collisions": background}
    write_json(out, {"scenario": asdict(case), "feedback": feedback.to_dict(), "trajectory": trajectory,
                     "events": analyze_events(case, trajectory), "stats": stats})
    return stats


def collect(target, original, destination, count, parameters, identity):
    scenarios = original.candidates[:count]
    seed = original.manifest["environment_seed"]
    specification = {
        "format": "collision-execution-bank", "sut_id": target, "environment_seed": seed,
        "contract": {"native_original": original.snapshot_fingerprint, "native_timing": timing_contract(),
                     "rss": measurement_contract(), "reactive_traffic": True, **parameters, **identity},
        "scenarios": [asdict(case) for case in scenarios],
    }
    if original.domain is not None:
        specification["parameter_definition"] = original.domain.to_dict()
    destination.mkdir(parents=True, exist_ok=True)
    freeze(destination / "collection_protocol.json", {
        **{k: v for k, v in specification.items() if k != "scenarios"},
        "candidate_ids": [c.scenario_id for c in original.candidates],
    })
    path = destination / "manifest.json"
    if path.exists():
        old = read_json(path)
        if all(old.get(k) == v for k, v in specification.items()) and old["candidate_count"] == count:
            return ExecutionBank(destination), old["collection"]
    accepted = {}
    pending = []
    for i, case in enumerate(scenarios):
        out = destination / "executions" / f"{i:06d}.json.gz"
        if out.exists():
            saved = read_json(out)
            if saved["scenario"] != asdict(case) or saved["feedback"]["rss_contract"] != measurement_contract():
                raise ValueError(f"Reactive physical receipt differs from the registered measurement at {out}")
            accepted[i] = saved["stats"]
        else:
            pending.append((i, case))
    started = perf_counter()
    (destination / "executions").mkdir(exist_ok=True)
    ledger_path = destination / "calls.jsonl"
    events = ([loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
              if ledger_path.exists() else [])
    calls = max((r["call"] for r in events), default=0)
    with ledger_path.open("a", encoding="utf-8", buffering=1) as ledger:
        with ProcessPoolExecutor(max_workers=COLLECTION_WORKERS, mp_context=mp.get_context("spawn"),
                                 initializer=(initialize_worker if target in PUBLIC else _initialize_collection),
                                 initargs=(() if target in PUBLIC else (target,))) as pool:
            cases = iter(pending)
            jobs = {}

            def submit(i, case):
                nonlocal calls
                calls += 1
                ledger.write(dumps({"status": "scheduled", "call": calls, "index": i,
                                    "scenario_id": case.scenario_id}) + "\n")
                task = pool.submit(physical_call, target, case, i, destination, seed, parameters)
                jobs[task] = calls, i

            for _ in range(min(COLLECTION_WORKERS, len(pending))):
                submit(*next(cases))
            completed = 0
            while jobs:
                done, _ = wait(jobs, return_when=FIRST_COMPLETED)
                errors = []
                for job in done:
                    call, i = jobs.pop(job)
                    try:
                        row = job.result()
                    except Exception as error:
                        ledger.write(dumps({"status": "failed", "call": call, "index": i,
                                            "exception": repr(error)}) + "\n")
                        errors.append(error)
                    else:
                        accepted[i] = row
                        ledger.write(dumps({"status": "complete", "call": call, **row}) + "\n")
                        completed += 1
                        if completed % 100 == 0 or completed == len(pending):
                            print(target, "native reactive traffic",
                                  f"{completed}/{len(pending)} new calls", flush=True)
                if errors:
                    raise errors[0]
                for _ in done:
                    next_case = next(cases, None)
                    if next_case is not None:
                        submit(*next_case)
    rows = list(accepted.values())
    if set(accepted) != set(range(count)):
        raise ValueError(f"Reactive collection is incomplete at {destination}")
    stats = {
        "episodes": count, "collisions": sum(r["collision"] for r in rows),
        "collision_rate": sum(r["collision"] for r in rows) / count,
        "background_collision_episodes": sum(bool(r["native_background_collisions"]) for r in rows),
        "sum_call_wall_s": sum(r["wall_s"] for r in rows),
        "sum_native_execution_wall_s": sum(r["execution_s"] for r in rows),
        "sum_native_simulated_s": sum(r["simulated_s"] for r in rows),
        "last_collection_wall_s": perf_counter() - started,
        "scheduled_calls": calls, "steps_without_published_execution": calls - len(rows),
    }
    write_json(path, {**specification, "status": "complete", "candidate_count": count, "collection": stats})
    return ExecutionBank(destination), stats


def pilot(originals, identity):
    gate_path = OUTPUT / "pilot_gate.json"
    attempts = []
    if gate_path.is_file():
        gate = read_json(gate_path)
        for target in PUBLIC:
            current = identity["targets"][target]["paired_controller"]
            recorded = gate["identity"]["targets"][target]["paired_controller"]
            if not specification_matches(recorded["reactive"], current["reactive"]):
                raise ValueError(f"The reactive pilot used another runtime for {target}")
            current["reactive"] = recorded["reactive"]
        if gate["identity"] != identity:
            raise ValueError("The registered reactive pilot consumed another physical measurement contract")
        attempts = gate["attempts"]
        if gate["passed"]:
            final = attempts[-1]
            projected = projected_collection_wall(final["targets"])
            selected = 2000 if projected <= 4 * 3600 else 1000
            if final.get("projected_collection_wall_s_for_8000_calls") != projected or (
                gate["candidates_per_target"] != selected
            ):
                final["projected_collection_wall_s_for_8000_calls"] = projected
                gate["candidates_per_target"] = selected
                write_json(gate_path, gate)
                print(f"Recomputed collection wall-time projection from the accepted pilot "
                      f"{projected / 3600:.2f} hours, {selected} candidates per ADS", flush=True)
            return gate
        if len(attempts) == len(PARAMETERS):
            raise RuntimeError("Reactive pilot gate failed after both registered parameter corrections")
    for i in range(len(attempts), len(PARAMETERS)):
        parameters = PARAMETERS[i]
        stats = {}
        for target, original in originals.items():
            destination = OUTPUT / "physical" / f"settle_{parameters['settle_time_s']:g}" / target
            _, stats[target] = collect(target, original, destination, PILOT, parameters,
                                       identity["targets"][target])
        projected = projected_collection_wall(stats)
        serial = sum(r["sum_call_wall_s"] for r in stats.values()) * 2000 / PILOT
        plausible = sum(0.02 < r["collision_rate"] < 0.95 for r in stats.values())
        background = sum(r["background_collision_episodes"] for r in stats.values())
        passed = plausible >= 3 and not background
        attempts.append({"parameters": parameters, "targets": stats, "passed": passed,
                         "plausible_target_rates": plausible, "background_collision_episodes": background,
                         "projected_serial_wall_s_for_8000_calls": serial,
                         "projected_collection_wall_s_for_8000_calls": projected})
        gate = {"passed": passed, "identity": identity, "attempts": attempts,
                "candidates_per_target": (2000 if projected <= 4 * 3600 else 1000) if passed else None}
        write_json(gate_path, gate)
        print(f"Reactive pilot gate {i + 1}: {plausible}/4 plausible rates, {background} background "
              f"collisions, projected {projected / 3600:.2f} collection hours", flush=True)
        if passed:
            return gate
    raise RuntimeError("Reactive pilot gate failed after both registered parameter corrections")


def projected_collection_wall(stats):
    return sum(row["last_collection_wall_s"] for row in stats.values()) * 2000 / PILOT


def bank_input(bank, candidates, fingerprint):
    return candidates, bank.domain, fingerprint, bank, ev.cached_labels(candidates, bank)


def select_random(candidates, oracle, *, domain, initial_indices, budget, probabilities):
    return select_static(candidates, oracle, initial_indices=initial_indices,
                         budget=budget, probabilities=probabilities)


def random_options(target, seed, original):
    count = len(original[0])
    if count != 2000:
        return {"probabilities": np.random.default_rng(seed).random(count).tolist()}
    order = original_result(target, seed, "random", original)["selected_indices"]
    priorities = np.zeros(count)
    priorities[order] = np.linspace(1, 1 / (len(order) + 1), len(order))
    return {"probabilities": priorities.tolist()}


def selector_options(base, history, candidates, model_spec):
    scale = MarginScale(**model_spec["margin_scale"])
    w = read_json(ev.OUTPUT / "evidence_weights.json")
    options = {"pretrained": base, "sources": build_sources(base, history, candidates, scale),
               "margin_scale": scale, "lambda_r": w["lambda_r"], "lambda_w": w["lambda_w"],
               "joint_online": True}
    gp_options = {"margin_scale": scale, "lambda_r": w["lambda_r"], "query_order": None,
                  "snapshot_counts": (0,)}
    pooled_data = (np.concatenate([a.x for a in history]), np.concatenate([a.collision for a in history]),
                   scale.transform(np.concatenate([a.continuous_margin for a in history])))
    return {
        "joint": (joint_selection.select, {**options, "ucb": True}),
        "joint_greedy": (joint_selection.select, {**options, "ucb": False}),
        gp.POOLED: (gp.select, {**gp_options, "pretrained": base, "device": "cuda", "history": pooled_data}),
        gp.TARGET: (gp.select, {**gp_options, "pretrained": raw_kernel(base, joint=True), "device": "cpu",
                                "history": None}),
        "rgpe_mean": (rgpe.select, {"acquisition": "mean", "fitted_history": rgpe.fit_history(history)}),
        "random": (select_random, {}),
    }


def evaluate(target, seed, mode, condition, bank, selector, options, identity):
    candidates = bank[0]
    path = OUTPUT / "paid" / condition / f"candidates_{len(candidates)}" / target / f"seed_{seed}" / f"{mode}.json.gz"
    prefix = initial_indices(len(candidates), ev.INIT, seed)
    budget = ev.BUDGET["highway"]
    spec = {"target": target, "seed": seed, "method": mode, "traffic": condition, "bank": bank[2],
            "initial_indices": prefix, "budget": budget, **identity}
    if path.exists():
        data = read_json(path)
        recorded = data["specification"]
        if not specification_matches(recorded, spec, source_fields={
            "source_implementation": "experiments/comparisons/diagnostics/reactive_traffic.py"
        }):
            raise ValueError(f"Reactive replay uses another implementation at {path}")
        spec = recorded
    else:
        if mode == "rgpe_mean":
            options = {**options, "seed": seed}
        result, feedback_hash = run_selector(bank, selector, {**options, "initial_indices": prefix},
                                            budget=budget, native_rss=condition == "scripted")
        data = {"specification": spec, "result": compact_result(result),
                "paid_feedback_hash": feedback_hash, "new_physical_calls": 0,
                "metrics": metrics_discovery(result, bank[4]())}
        validate_cache(data, spec, path)
        write_json(path, data)
    validate_cache(data, spec, path)
    if mode == "random" and not np.array_equal(
        np.argsort(-np.asarray(options["probabilities"]))[:budget],
        data["result"]["selected_indices"],
    ) and len(candidates) == 2000:
        raise ValueError("Reactive Random did not reuse the sealed scripted query sequence")
    return {"metrics": data["metrics"], "selected_indices": data["result"]["selected_indices"],
            "path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)}


def original_result(target, seed, mode, bank):
    if mode == "rgpe_mean":
        path = RGPE_OUTPUT / "highway/paid" / SCENE / target / f"seed_{seed}/rgpe_mean.json.gz"
        match = "initial_indices"
    else:
        directory, _ = cohort_results.directory_for("highway", SCENE, target, seed, "discovery", mode)
        path = directory / f"{mode}.json.gz"
        match = "initial"
    data = read_json(path)
    spec = data["specification"]
    if (spec["bank"] != bank[2] or spec[match] != initial_indices(len(bank[0]), ev.INIT, seed)
            or spec["budget"] != ev.BUDGET["highway"]):
        raise ValueError(f"Scripted comparator differs from the sealed original at {path}")
    order = data["result"]["selected_indices"]
    return {"metrics": metrics_discovery(data["result"], bank[4]()), "selected_indices": order,
            "path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)}


def compare(banks, originals):
    history, _, _ = ablation_replay.scene_inputs("highway", SCENE)
    base, model_spec = ablation_replay.joint_model("highway", SCENE, history)
    candidates = banks[TARGETS[0]][0]
    options = selector_options(base, history, candidates, model_spec)
    if any(bank[0] != candidates for bank in banks.values()):
        raise ValueError("Reactive ADS banks must share candidate coordinates and order")
    identity = {"model_version": model_version(base),
                "source_implementation": sha256_file(Path(__file__))}
    rows = {}
    with ThreadPoolExecutor(max_workers=METHOD_WORKERS) as cpu, ThreadPoolExecutor(max_workers=1) as gpu:
        jobs = {}
        for condition, by_target in (("reactive", banks), ("scripted", originals)):
            for target, bank in by_target.items():
                for seed in ev.SEEDS:
                    for mode, (selector, settings) in options.items():
                        key = (condition, target, seed, mode)
                        if condition == "scripted" and len(candidates) == 2000:
                            jobs[cpu.submit(original_result, target, seed, mode, bank)] = key
                        else:
                            pool = gpu if mode == gp.POOLED else cpu
                            if mode == "random":
                                settings = random_options(target, seed, originals[target])
                            jobs[pool.submit(evaluate, target, seed, mode, condition, bank,
                                             selector, settings, identity)] = key
        for n, job in enumerate(as_completed(jobs), 1):
            key = jobs[job]
            rows[key] = job.result()
            print(*key, f"{n}/{len(jobs)} reactive comparison receipts", flush=True)
    return rows, identity


def publish(rows, gate, stats, banks, originals, identity):
    conditions = ("scripted", "reactive")
    matrix = np.empty((len(conditions), len(TARGETS), 1, len(ev.SEEDS), len(METHODS), 2))
    for (condition, target, seed, method), row in rows.items():
        cell = conditions.index(condition), TARGETS.index(target), 0, ev.SEEDS.index(seed), METHODS.index(method)
        matrix[cell] = [row["metrics"][metric] for metric in DISCOVERY_METRICS]
    paired = {
        c: {mode: paired_summary(matrix[i], ads_ids=TARGETS, ads_families=TARGETS, methods=METHODS,
                                 baseline=mode, lower_better=(False, False))
            for mode in METHODS[1:]} for i, c in enumerate(conditions)
    }
    means = matrix.mean(axis=(1, 2, 3))
    physical = {}
    for target in TARGETS:
        a, b = originals[target][4](), banks[target][4]()
        physical[target] = {**stats[target], "scripted_collision_rate": float(a.mean()),
                            "became_collision": int((~a & b).sum()), "averted_collision": int((a & ~b).sum())}
    first = gate["attempts"][:-1]
    total_new = sum(p["episodes"] for p in stats.values()) + sum(
        v["episodes"] for attempt in first for v in attempt["targets"].values()
    )
    result = {
        "scene": SCENE, "targets": TARGETS, "seeds": ev.SEEDS, "methods": METHODS, "conditions": conditions,
        "budget": ev.BUDGET["highway"], "candidates_per_target": gate["candidates_per_target"],
        "physical_costs_by_target": physical, "new_physical_calls": total_new, "models_retrained": 0,
        "gate": gate, "identity": identity, "metrics": DISCOVERY_METRICS, "task_metrics": matrix,
        "paired_within_condition": paired, "mean_by_condition": means,
        "mean_ranks_by_condition": rankdata(-means[:, :, 0], axis=1),
        "mean_change_reactive_minus_scripted": means[1] - means[0],
        "receipts": [dict(traffic=c, target=t, seed=s, method=m, **r)
                     for (c, t, s, m), r in sorted(rows.items())],
    }
    lines = ["# Reactive cut-in sensitivity", "",
             f"{len(TARGETS)} ADSs, {gate['candidates_per_target']:,} matched candidates per ADS, "
             f"five common seeds and {total_new:,} native closed-loop calls across all pilot configurations.", "",
             f"The accepted pilot projected "
             f"{gate['attempts'][-1]['projected_collection_wall_s_for_8000_calls'] / 3600:.2f} hours of "
             "collection wall time for the full cohort at the registered concurrency.", "",
             "| Method | Scripted C(B) | Reactive C(B) | ΔC(B) | Scripted rank | Reactive rank |",
             "|:---|---:|---:|---:|---:|---:|"]
    ranks = result["mean_ranks_by_condition"]
    for i, method in enumerate(METHODS):
        lines.append(f"| {method} | {means[0, i, 0]:.2f} | {means[1, i, 0]:.2f} | "
                     f"{means[1, i, 0] - means[0, i, 0]:+.2f} | {ranks[0, i]:g} | {ranks[1, i]:g} |")
    lines.extend(["", "| Comparator | Reactive HRT-JF ΔC(B) [95% CI] |",
                  "|:---|---:|"])
    for method in METHODS[1:]:
        estimates = paired["reactive"][method]["paired"]
        gain, low, high = (estimates[key][0, 0] for key in ("gain", "gain_ci_low", "gain_ci_high"))
        lines.append(f"| {method} | {gain:+.2f} [{low:+.2f}, {high:+.2f}] |")
    lines.extend(["", "| ADS | Scripted collision rate | Reactive rate | Native simulated s | Call wall s |",
                  "|:---|---:|---:|---:|---:|"])
    lines.extend(f"| {target} | {p['scripted_collision_rate']:.2%} | {p['collision_rate']:.2%} | "
                 f"{p['sum_native_simulated_s']:.1f} | {p['sum_call_wall_s']:.1f} |"
                 for target, p in physical.items())
    lines.extend(["", f"Native background collision episodes in the full reactive cohort "
                  f"{sum(p['background_collision_episodes'] for p in physical.values()):,}."])
    write_json(OUTPUT / "paired_results.json", json_ready(result))
    (OUTPUT / "paired_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    if any(not (diagnostics.OUTPUT / f"{study}.json").is_file() for study in diagnostics.TABLES):
        raise ValueError("Complete all five offline diagnostic reports before reactive collection")
    originals = {target: bank_for(SCENE, target) for target in TARGETS}
    implementation = {
        "base_world_sha256": sha256_file(Path(collision_env.__file__)),
        "reactive_world_sha256": sha256_file(Path(native_traffic.__file__)),
        "measurement_contract": measurement_contract(),
    }
    identity = {"targets": {t: {"qualification": qualification(t),
                               "paired_controller": verify_paired_controller(t, originals[t]),
                               **implementation} for t in TARGETS},
                "gate_parameters": list(PARAMETERS), "pilot_per_target": PILOT}
    gate = pilot(originals, identity)
    count = gate["candidates_per_target"]
    parameters = gate["attempts"][-1]["parameters"]
    banks, stats, scripted = {}, {}, {}
    for target, original in originals.items():
        root = OUTPUT / "physical" / f"settle_{parameters['settle_time_s']:g}" / target
        bank, stats[target] = collect(target, original, root, count, parameters,
                                      identity["targets"][target])
        banks[target] = bank_input(bank, bank.candidates, bank.snapshot_fingerprint)
        scripted[target] = bank_input(original, original.candidates[:count], original.snapshot_fingerprint)
    rows, models = compare(banks, scripted)
    publish(rows, gate, stats, banks, scripted, models)


if __name__ == "__main__":
    initialize_worker()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / "collection.lock", timeout=0):
        run()
    print("Reactive comparison published. Starting the supplemental acceptance checks.", flush=True)
    from experiments.comparisons.diagnostics.verification import finalize

    finalize()
