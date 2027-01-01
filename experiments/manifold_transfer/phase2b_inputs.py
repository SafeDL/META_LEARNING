"""Read-only Phase 2B input census. No simulator imports or historical study entry points."""
from pathlib import Path
from functools import lru_cache
from scripts import colab_runner as runner
from scripts.colab_bundle import read, sha256_file

ROOT = Path.cwd().resolve()
CACHE = Path("cache/colab_bundle")
M = Path("results/manifold_transfer")
G = M / "naturalistic_gmm"
B = M / "metadrive_regression"
JOINT = Path("results/lifelong_transfer/joint_likelihood")
HIGH = Path("results/k_shot_adaptation/data/history")
BANKS = [Path("results/low_rate/pilot/ramp_arrival_strata")] + [
    Path("results/low_rate/confirmation/banks") / ("two_vehicle_" + s)
    for s in ("unsignalized_intersection", "t_junction_merge", "unprotected_left_turn")]
LOW = {p.name: p for p in BANKS}
A_ROOT = {"ppo": Path("results/policy_regression/fixed_suite"),
          "dqn_continual": Path("results/dqn_continual_learning/policy_regression"),
          "continuous_sac": Path("results/unified_ablation/fixed_suite_regression/policy_regression/continuous_sac")}
VERSIONS = ["original_policy", "prepared_policy", "first_repair_policy", "second_repair_policy"]
ADS = dict(zip(("target_idm_mobil target_fvdm_lane target_linear_mpc target_nonlinear_trajectory "
                "target_uct target_beam target_ppo target_dqn continuous_sac decision_transformer "
                "online_mc_ppo social_attention_ddqn ccppo_round cl_inter md_ppo_hist di_drive_macro_dqn "
                "coptidice frenet_lattice cbf_qp md_idm_policy").split(),
               ("IDM-MOBIL FVDM-Lane Linear-MPC Nonlinear-MPC UCT Beam-Search PPO DQN SAC "
                "Decision-Transformer MC-PPO Social-DDQN CCPPO CL-PPO PPO-MD Macro-DQN "
                "COptiDICE Frenet-Lattice CBF-QP IDM-MD").split(), strict=True))
INTERNAL = {v: k for k, v in ADS.items()}
POLICY = {"PPO": "ppo", "SAC": "continuous_sac", "持续训练 DQN": "dqn_continual"}
SEEDS = (11, 23, 37, 53, 71)
SOURCES = dict(full="platform_b_ablations", mismatch="mismatch_gating", gmm="naturalistic_gmm_benchmark",
               A="lazy_nystrom_scaling", B="metadrive_regression")
BASES = [CACHE / ("rmt-win-base-" + k) / "inputs_sha256.json" for k in ("history", "targets")]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def relative(raw):
    return runner.resolve_sealed_path(raw, ROOT).relative_to(ROOT)


@lru_cache(None)
def candidates():
    return {v: relative(k) / "manifest.json" for k, v in read(M / "inputs.json.gz")["banks"].items()}


@lru_cache(None)
def refs(key):
    rows = read(M / (SOURCES[key] + ".json.gz"))["rows"]
    if key == "gmm":
        rows = rows["discovery"]
    out = {}
    for r in rows:
        task = (r["scene"], r["ads"], r.get("version", ""))
        name = "manifold_mismatch" if key == "mismatch" else "manifold"
        arm = r["methods"][name]
        compact = {k: r[k] for k in ("initial", "library", "removed", "sources", "digest", "budget",
                                      "clusters", "exact_decisions") if k in r}
        compact["baseline"] = {k: arm[k] for k in ("total", "hits100", "aurc", "q90", "paid", "nll",
                                                  "brier", "nll20", "brier20", "cluster100", "uu100",
                                                  "r100", "new100", "selected_indices") if k in arm}
        if key == "B":
            compact["lazy"] = r["methods"]["lazy_nystrom"]
        if key in ("A", "B"):
            compact["receipts"] = r["receipts"]
        elif key != "full":
            compact["anchor_hash"] = r["paid_feedback_hash"][name]
        group = out.setdefault(task, {})
        check(r["seed"] not in group, "Duplicate registration")
        group[r["seed"]] = compact
    check(len(out) == dict(full=74, mismatch=74, gmm=48, A=18, B=18)[key] and
          all(sorted(g) == ([81001] if key == "A" else list(SEEDS)) for g in out.values()), key)
    return out


def a_paths(scene, ads, version):
    policy = POLICY[ads]
    root = A_ROOT[policy] / scene
    kernel = root if policy == "continuous_sac" else JOINT / "policy_regression" / policy / scene
    recent = M / "paid/regression_recent" / scene / policy / version
    return root, kernel / "models/target_kernel.pt", recent


def history_paths(root, sac, version):
    ref = root / "reference"
    if sac:
        yield "h0", [ref / "history" / f"{i:06d}.json.gz" for i in range(500)]
    else:
        for name in ("ancestor", "parent"):
            yield name, [ref / "history" / name / f"{i:04d}.json.gz" for i in range(500)]
    for j in range(1, int(version[1:]) + 1):
        ledger = read(ref / f"random/queries/ledger_{j}.json")
        identity = ledger["specification"]["task"]["checkpoint_sha256"]
        paths = [ref / "query_executions" / (identity + "_" + q["scenario_id"].split(":")[-1] + ".json.gz")
                 for q in ledger["query_ledger"]]
        yield f"paid_policy_{j}", paths


def full_path(scene, ads, seed):
    rel = Path(scene) / ads / str(seed)
    if ads in ("md_idm_policy", "coptidice"):
        return M / "platform_b_expansion/paid" / rel / "discovery/manifold.json.gz"
    return M / "paid" / ("B" if scene in LOW else "A") / rel / "result.json.gz"


def required():
    wanted = {M / (name + ".json.gz") for name in SOURCES.values()}
    wanted.update([M / "inputs.json.gz", M / "calibration_frozen.json", M / "calibration_frozen.sha256",
                   G / "bank_registration.json", G / "gmm_models.json.gz", B / "admission_audit.json"])
    expected = {}
    for raw, sha in read(G / "gmm_models.json.gz")["inputs"].items():
        expected[relative(raw.replace("p2_standard_benchmark", "standard_benchmark"))] = sha
    check(len(expected) == 457, "GMM provenance")
    for bank in BANKS:
        wanted.update(bank / name for name in ("registration.json", "history/trials.json.gz",
                                              "target/trials.json.gz", "models/joint/target_kernel.pt"))
    for scene, ads, _ in refs("full"):
        wanted.update(full_path(scene, ads, s) for s in SEEDS)
    for (scene, ads, v), records in refs("mismatch").items():
        r = records[11]
        wanted.add(M / "mismatch/models" / scene / r["removed"] / "target_kernel.pt")
        if scene in LOW:
            if ads in ("coptidice", "md_idm_policy"):
                wanted.add(M / "platform_b_expansion/native" / scene / ads / "trials.json.gz")
        else:
            manifest = HIGH / scene / "manifest.json"
            wanted.update([manifest, JOINT / "models" / scene / "joint/target_kernel.pt",
                           candidates()[r["digest"]], M / "measurements" / (r["digest"] + ".json.gz")])
            wanted.update(manifest.parent / a["path"] for a in read(manifest)["archives"])
    reg = read(G / "bank_registration.json")
    for s in reg["plans"]:
        wanted.add(G / "models" / s / "m6/joint/target_kernel.pt")
        for part, names in [("history", reg["history"]), ("target", reg["targets"])]:
            for a in names:
                wanted.add(G / "banks" / s / part / a / "trials.json.gz")
    for (scene, ads, version), group in refs("A").items():
        root, kernel, recent = a_paths(scene, ads, version)
        i = int(version[1:])
        wanted.update([root / "registration.json", root / "truth" / VERSIONS[i] / "sealed.json",
                       kernel, recent / "hyperbo.pt", recent / "margins.json.gz", recent / "hyperbo.json"])
        expected[root / "truth" / VERSIONS[i+1] / "sealed.json"] = group[81001]["digest"]
        for j in range(1, i+1):
            wanted.add(root / f"reference/random/queries/ledger_{j}.json")
        for _, paths in history_paths(root, ads == "SAC", version):
            wanted.update(paths)
    audit = read(B / "admission_audit.json")
    for scene, ads, version in refs("B"):
        wanted.add(B / "models" / scene / ads / "kernel.pt")
        i = int(version[1:])
        for j, part in [(j, "history") for j in range(i+1)] + [(i, "target"), (i+1, "target")]:
            key = f"{scene}/{ads}/v{j}/{part}"
            expected[B / key / "trials.json.gz"] = audit["banks"][key]["sha256"]
    return wanted | expected.keys(), expected


def coverage():
    files, bases = {}, {}
    for path in BASES:
        data = read(path)
        check(data["base_name"] == path.parent.name and data["file_count"] == len(data["files"])
              and not files.keys() & data["files"].keys(), "Base inventory")
        files.update(data["files"])
        bases[path.parent.name] = sha256_file(path)
    paths, expected = required()
    bad = []
    for path in sorted(paths):
        meta = files.get(path.as_posix(), {})
        sha = meta.get("sha256")
        if not sha or len(sha) != 64 or sha != expected.get(path, sha):
            bad.append(path.as_posix())
    check(not bad, "Missing or mismatched inputs\n" + "\n".join(bad))
    return dict(base_coverage_verified=True, base_manifests=bases, required_count=len(paths),
                required_sha256=runner.digest({p.as_posix(): files[p.as_posix()]["sha256"] for p in paths}))
