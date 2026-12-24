"""Check published policies on the four native map layouts with default routes."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from controllers.metadrive.published import (
    MANIFEST,
    load_profile_for_audit,
    load_visible_policy,
    retained_manifest,
)
from experiments.collection.metadrive.gate_zero import REPORT, SEED, episode, independent_run
from experiments.collection.metadrive.verify_candidates import CATALOG, load_candidate

MAPS = ("SrS", "O", "SX", "SC")
REGISTERED = ("md_ppo_expert", "md_cpq_hist", "md_ppo_hist", "md_sac_hist")
MODULE = "experiments.collection.metadrive.road_interfaces"


def sweep(profile, full_route=False, all_candidates=False):
    factory = load_visible_policy
    if all_candidates:
        factory = load_profile_for_audit if profile in REGISTERED else load_candidate
    horizon = 1000 if full_route else 120
    return {road: episode(profile, factory, road, horizon) for road in MAPS}


def paired_replays(profile, options):
    first = independent_run(profile, MODULE, *options)
    second = independent_run(profile, MODULE, *options)
    if first != second:
        raise ValueError(f"Independent map sweeps differ for {profile}")
    return profile, [first, second]


def audit(full_route=False, all_candidates=False):
    options = ["--full-route"] if full_route else []
    profiles = retained_manifest()["profiles"]
    if all_candidates:
        options.append("--all-candidates")
        manifest = json.loads(MANIFEST.read_text())
        candidates = json.loads(CATALOG.read_text()) | manifest["candidates"]
        profiles = {name: manifest["profiles"][name] for name in REGISTERED} | candidates
    with ThreadPoolExecutor(max_workers=3) as workers:
        runs = dict(workers.map(partial(paired_replays, options=options), profiles))
    report = {
        "seed": SEED,
        "horizon": 1000 if full_route else 120,
        "traffic_density": 0,
        "routes": "native default spawn and destination",
        "policies": {
            name: {"checkpoint": row["checkpoint"], "runs": runs[name]}
            for name, row in profiles.items()
        },
    }
    filename = "full_route_replays.json" if full_route else "road_interfaces.json"
    path = REPORT.with_name(filename if all_candidates else "retained_" + filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", metavar="PROFILE")
    parser.add_argument(
        "--full-route", action="store_true", help="Drive the default routes for up to 1000 steps"
    )
    parser.add_argument(
        "--all-candidates", action="store_true", help="Reproduce the eight-weight screening audit"
    )
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(sweep(args.episode, args.full_route, args.all_candidates)))
    else:
        audit(args.full_route, args.all_candidates)
