"""Evaluator-only source data for the eight wide-domain scenes in Fig. 4."""

from collections import defaultdict
from functools import lru_cache

from experiments.manifold_transfer.report import ADS_NAMES
from experiments.plotting.manuscript import RESULTS_DIR
from experiments.plotting.manuscript.highway_replays import HIGHWAY_CASES
from experiments.plotting.manuscript.metadrive_replays import SCENE_CONFIG, _native_dir_for
from experiments.storage import read_json, sha256_file

SCENES = {
    **{s["scene"]: s["title"] for s in HIGHWAY_CASES},
    **{s: c["title"].split(" · ")[1] for s, c in SCENE_CONFIG.items()},
}
SCENES["cut_out_rear_gap"] = "Cut-out"
SCENES["ramp_arrival_strata"] = "Ramp merging"
PLATFORMS = {"A": "HighwayEnv", "B": "MetaDrive"}
PROTOCOL = {"A": (2000, 200), "B": (1200, 180)}
SEEDS = [11, 23, 37, 53, 71]
PARADIGMS = {
    "Rule-based": ("IDM-MOBIL", "FVDM-Lane", "IDM-MD"),
    "Planning": ("Linear-MPC", "Nonlinear-MPC", "Frenet-Lattice", "CBF-QP"),
    "Tree search": ("UCT", "Beam-Search"),
    "Learning": ("PPO", "DQN", "SAC", "Decision-Transformer", "MC-PPO", "Social-DDQN",
                 "CCPPO", "CL-PPO", "PPO-MD", "Macro-DQN", "COptiDICE"),
}


def _truth_path(library, scene, ads, digest):
    if library == "A":
        return RESULTS_DIR / "measurements" / f"{digest}.json.gz"
    native = _native_dir_for(scene, ads)
    single = native / "trials.json.gz"
    return single if single.exists() else native.parent.parent / "trials.json.gz"


def evaluation_tasks():
    """Count native pool labels once per admitted ADS–scene, independently of test outcomes."""
    groups = defaultdict(list)
    base = read_json(RESULTS_DIR / "evaluation.json.gz")["rows"]
    extra = read_json(RESULTS_DIR / "platform_b_expansion.json.gz")["rows"]["discovery"]
    for row in base + extra:
        if row["library"] in PROTOCOL:
            groups[row["library"], row["scene"], row["ads"]].append(row)

    # Several MetaDrive policies share a single scene-level trial archive.
    @lru_cache(maxsize=4)
    def trials(path):
        return read_json(path), sha256_file(path)

    tasks = []
    for (lib, scene, key), records in groups.items():
        ads = ADS_NAMES[key]
        pool, budget = PROTOCOL[lib]
        if sorted(r["seed"] for r in records) != SEEDS:
            raise ValueError(f"Incomplete or duplicated task: {scene}/{ads}")
        digest, = {r["digest"] for r in records}
        data, checksum = trials(_truth_path(lib, scene, key, digest))
        rows = data[key] if isinstance(data, dict) else data
        if len(rows) != pool or (lib == "B" and checksum != digest):
            raise ValueError(f"Pool mismatch: {scene}/{ads}")
        total = sum(row["collision"] for row in rows)
        if not 0 < total <= pool or any(
            r["budget"] != budget or {m["total"] for m in r["methods"].values()} != {total}
            for r in records
        ):
            raise ValueError(f"Invalid collision count or inconsistent denominator: {scene}/{ads}")
        paradigm, = [label for label, names in PARADIGMS.items() if ads in names]
        tasks.append(dict(platform=PLATFORMS[lib], scene=SCENES[scene], ads=ads, paradigm=paradigm,
                          pool_size=pool, C_tot=total, T=budget, ratio=total / budget,
                          budget_sparse=1 <= total < budget, truth_sha256=checksum))

    order = list(SCENES.values())
    counts = [sum(t["scene"] == s for t in tasks) for s in order]
    if counts != [12, 12, 12, 12, 5, 8, 5, 8]:
        raise ValueError(f"Unexpected admission counts: {counts}")
    return sorted(tasks, key=lambda t: (order.index(t["scene"]), t["ads"]))
