"""Read paid discovery examples and their recorded vehicle poses and road geometry."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.protocol import ROOT
from experiments.storage import read_json, sha256_file

RELEASE = ROOT / "results/unified_ablation"
METADRIVE = ROOT / "results/metadrive_transfer"
CURVE = RELEASE / "metadrive_extension/curve_following"
TARGETS = {"highway": ("online_mc_ppo", "OnlineMC PPO"),
           "metadrive": ("di_drive_macro_dqn", "Macro-action DQN")}
SCENE_LABELS = {
    "car_following_braking_onset": "Lead-vehicle braking",
    "cut_in_onset": "Cut-in",
    "cut_out_rear_gap": "Cut-out with rear traffic",
    "side_encroachment": "Side encroachment",
    "ramp_merge": "Ramp merge",
    "roundabout_yield": "Roundabout yield",
    "unsignalized_intersection": "Unsignalized intersection",
    "curve_following": "Curve following",
}
HIGHWAY_ACTOR = {"car_following_braking_onset": "lead", "cut_in_onset": "cut_in",
                 "cut_out_rear_gap": "lead", "side_encroachment": "intruder"}
SEED = 11


@dataclass
class Replay:
    scene: str
    ads: str
    times: np.ndarray
    actors: dict[str, np.ndarray]  # x, y, heading, length, width
    scenario_actor: str
    partner: str
    collision: int
    surfaces: list
    sidewalks: list
    markings: list  # (polyline or individual dash, broken, yellow)
    ego_speed: np.ndarray | None
    source: dict


def paired_discovery(platform, replay):
    """Read the same seeded discovery task with and without joint RSS feedback."""
    source = replay.source
    report = read_json(RELEASE / "comparative_evaluation" / platform / "paired_results.json")
    prefix = f"/{replay.scene}/{source['target']}/seed_{source['seed']}/"
    results, specifications = {}, {}
    for method in ("joint", "collision_only"):
        receipt = next(row for row in report["receipts"]
                       if row["experiment"] == "discovery"
                       and row["file"].endswith(f"{prefix}{method}.json.gz"))
        path = ROOT / receipt["file"]
        if sha256_file(path) != receipt["sha256"]:
            raise ValueError(f"Discovery receipt differs at {path}")
        run = read_json(path)
        spec = run["specification"]
        queries = run["result"]["queries"]
        indices = [query["index"] for query in queries]
        collisions = [query["feedback"]["collision"] for query in queries]
        curve = [0, *np.cumsum(collisions).tolist()]
        hit = next((q["query"] for q in queries if q["index"] == source["case_index"]
                    and q["feedback"]["scenario_id"] == source["candidate_id"]
                    and q["feedback"]["collision"]), None)
        if (curve[1:] != run["metrics"]["curve"] or len(indices) != spec["budget"]
                or indices[:len(spec["initial"])] != spec["initial"] or len(set(indices)) != len(indices)):
            raise ValueError(f"Invalid discovery trace at {path}")
        if method == "joint" and hit != source["paid_query"]:
            raise ValueError(f"Paired discovery differs from the rendered execution at {path}")
        results[method] = {"case_query": hit, "collisions_at_budget": curve[-1], "curve": curve,
                           "ledger": receipt["file"], "sha256": receipt["sha256"]}
        specifications[method] = {key: spec[key] for key in ("initial", "bank", "budget")}
    if specifications["joint"] != specifications["collision_only"]:
        raise ValueError("Discovery cases do not share a bank, initial prefix and query budget")
    return {"number_initial": len(specifications["joint"]["initial"]),
            "budget": specifications["joint"]["budget"], **results}


def highway_record(scene, target, index):
    from highway_env.road.graphics import LaneGraphics

    from experiments.joint_likelihood.highway import bank_for
    from simulator.highway.collision_env import default_lane_centers

    bank = bank_for(scene, target)
    path = bank.execution_path(index)
    raw = read_json(path)
    trajectory = raw["trajectory"]
    impact = next(i for i, frame in enumerate(trajectory) if frame["collision"])
    frames = trajectory
    names = [actor["actor_id"] for actor in frames[0]["actors"]]
    if any([actor["actor_id"] for actor in frame["actors"]] != names for frame in frames):
        raise ValueError(f"Recorded actor order changes in {path}")
    fields = ("x", "y", "heading", "length", "width")
    actors = {name: np.array([[frame["actors"][j][key] for key in fields] for frame in frames])
              for j, name in enumerate(names)}
    ego = names.index("ego")
    speeds = np.array([frame["actors"][ego]["speed"] for frame in frames])
    lanes = default_lane_centers(scene)
    if scene == "side_encroachment":
        lanes = (0., 4.) if raw["scenario"]["categories"]["side"] == "left" else (4., 8.)
    bottom, top = lanes[0] - 2, lanes[-1] + 2
    surfaces = [np.array([[0, bottom], [2000, bottom], [2000, top], [0, top]])]
    boundaries = [bottom, *(y + 2 for y in lanes[:-1]), top]
    markings = [(np.array([[0, y], [2000, y]]), False, False) for y in (bottom, top)]
    starts = np.arange(0, 2000, LaneGraphics.STRIPE_SPACING)
    ends = np.minimum(starts + LaneGraphics.STRIPE_LENGTH, 2000)
    for y in boundaries[1:-1]:
        markings.extend((np.array([[start, y], [end, y]]), True, False)
                        for start, end in zip(starts, ends, strict=True))
    return (path, raw["scenario"]["scenario_id"], np.array([f["time_s"] for f in frames]),
            actors, frames[impact]["collision_partner"], impact, surfaces, [], markings, speeds)


def metadrive_map_config(scene):
    from experiments.metadrive_transfer.gate_zero import road_config

    base = CURVE if scene == "curve_following" else METADRIVE / "scene_design"
    design = read_json(base / "frozen_coordinates.json")
    return dict(road_config(design["maps"][scene], design["window_steps"]), random_spawn_lane_index=False)


def metadrive_geometry(scene):
    from metadrive import MetaDriveEnv

    from experiments.metadrive_transfer.gate_zero import SEED as MAP_SEED
    from experiments.metadrive_transfer.gate_zero import initialize_runtime

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    initialize_runtime()
    config = metadrive_map_config(scene)
    env = MetaDriveEnv(config)
    try:
        # Reset only to load the public map at its registered seed. Poses come from disk.
        env.reset(seed=MAP_SEED)
        road_map = env.current_map
        features = road_map.get_map_features(interval=0.5).values()
        surfaces = [np.asarray(f["polygon"])[:, :2] for f in features
                    if f["type"].startswith("LANE_SURFACE_")]
        sidewalks = [np.asarray(f["polygon"])[:, :2] for f in features if f["type"] == "ROAD_EDGE_SIDEWALK"]
        markings = [(np.asarray(f["polyline"])[:, :2], False, "YELLOW" in f["type"])
                    for f in features if f["type"].startswith("ROAD_LINE_SOLID_")]
        # PGBlock constructs a painted segment from every other pair of 2 m samples.
        for feature in road_map.get_boundary_line_vector(interval=2).values():
            if feature["type"].startswith("ROAD_LINE_BROKEN_"):
                points = np.asarray(feature["polyline"])[:, :2]
                markings.extend((points[i:i + 2], True, "YELLOW" in feature["type"])
                                for i in range(0, len(points) - 1, 2))
    finally:
        env.close()
    return surfaces, sidewalks, markings, config["physics_world_step_size"] * config["decision_repeat"]


def metadrive_record(scene, target, index, bank):
    from experiments.metadrive_transfer.physical import BLOCK_SIZE

    block, offset = divmod(index, BLOCK_SIZE)
    base = CURVE if scene == "curve_following" else METADRIVE
    path = base / "physical/target" / scene / target / f"block_{block:02d}.json.gz"
    data = read_json(path)
    if (sha256_file(path) != bank["blocks"][block] or data["design_sha256"] != bank["design"]
            or (data["profile"], data["scene"]) != (target, scene)):
        raise ValueError(f"Native MetaDrive record differs from the registered bank at {path}")
    raw = data["records"][offset]
    impact = next(tick for tick, events in raw["events_by_tick"] if "crash_vehicle" in events)
    samples = np.asarray(raw["trajectory"])[:, :, [0, 1, 4, 5, 6]]
    surfaces, sidewalks, markings, dt = metadrive_geometry(scene)
    case_id = "/".join(map(str, (scene, *raw["coordinate"])))
    return (path, case_id, np.arange(len(samples)) * dt, {"ego": samples[:, 0], "traffic": samples[:, 1]},
            "traffic", impact, surfaces, sidewalks, markings, None)


def load_replays(platform):
    target, ads = TARGETS[platform]
    report = read_json(RELEASE / "comparative_evaluation" / platform / "paired_results.json")
    featured = read_json(RELEASE / "manuscript_evidence/online_mc_case_trajectory.json")
    for scene in report["scenes"]:
        suffix = f"/{scene}/{target}/seed_{SEED}/joint.json.gz"
        receipt = next(row for row in report["receipts"]
                       if row["experiment"] == "discovery" and row["file"].endswith(suffix))
        ledger_path = ROOT / receipt["file"]
        if sha256_file(ledger_path) != receipt["sha256"]:
            raise ValueError(f"Registered discovery ledger differs at {ledger_path}")
        ledger = read_json(ledger_path)
        spec = ledger["specification"]
        is_featured = scene == featured["scene"] and target == featured["target"]
        queries = ledger["result"]["queries"][len(spec["initial"]):]
        query = next(q for q in queries if q["feedback"]["collision"]
                     and (not is_featured or q["index"] == featured["case_index"]))
        index = query["index"]
        if platform == "highway":
            record = highway_record(scene, target, index)
        else:
            record = metadrive_record(scene, target, index, spec["bank"])
        path, case_id, times, actors, partner, impact, surfaces, sidewalks, markings, ego_speed = record
        digest = sha256_file(path)
        if (case_id != query["feedback"]["scenario_id"] or partner not in actors or impact < 2
                or (is_featured and (digest != featured["physical_sha256"]
                    or query["query"] != featured["runs"]["joint"]["case_query"]
                    or times[impact] != featured["collision_time_s"]
                    or times[-1] != featured["execution_end_s"] or partner != featured["collision_partner"]))):
            raise ValueError(f"Native trajectory differs from paid discovery at {path}")
        source = {"scene": scene, "target": target, "seed": SEED, "case_index": index, "candidate_id": case_id,
                  "paid_query": query["query"], "ledger": receipt["file"], "ledger_sha256": receipt["sha256"],
                  "physical_record": Path(path).relative_to(ROOT).as_posix(), "physical_sha256": digest,
                  "collision_time_s": round(float(times[impact]), 6), "collision_partner": partner,
                  "execution_end_s": round(float(times[-1]), 6),
                  "prequery_collision_probability": query["prequery_probability"],
                  "observed_rss_margin": query["feedback"]["safety"]["rss_margin"],
                  "recorded_frame_count": len(times), "sample_interval_s": float(times[1] - times[0])}
        actor = HIGHWAY_ACTOR[scene] if platform == "highway" else "traffic"
        yield Replay(scene, ads, times, actors, actor, partner, impact, surfaces, sidewalks, markings, ego_speed, source)
