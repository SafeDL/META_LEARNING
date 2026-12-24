"""Blind pilot designs. All four role and distance conventions are in physical units."""

from pathlib import Path

import numpy as np

from experiments.storage import freeze, sha256_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/low_rate"
HW = "wide_dual_merge_overtake"
MD = "two_vehicle_ramp_merge"
HW_ALT = "squeeze_with_delayed_braking"
MD_ALT = "ramp_with_leading_passer"
SEEDS = [11, 23, 37, 53, 71]
HW_H = ["history_idm_mobil", "history_fvdm_lane", "history_linear_mpc", "history_nonlinear_trajectory"]
HW_T = ["target_idm_mobil", "target_linear_mpc", "target_uct", "target_ppo", "online_mc_ppo",
        "decision_transformer", "independent_beam", "target_dqn", "independent_ppo", "independent_dqn"]
MD_H = ["target_linear_mpc", "md_ppo_expert", "copo_inter", "md_sac_hist"]
MD_T = ["ccppo_round", "ippo_inter", "cl_inter", "md_ppo_hist", "di_drive_macro_dqn"]
NAMES = [HW, HW_ALT, MD, MD_ALT]
# Each tier has one outward and one inward option, chosen only by the blind counts.
LEVELS = ["base", "open", "tight", "open_more", "tight_more"]
HW_FIELDS = ["ego_speed_mps", "lead_gap_m", "closing_mps", "merge_gap_m", "delay_s",
             "rear_gap_m", "rear_gain_mps"]
MD_FIELDS = ["ego_distance_m", "ego_speed_mps", "merge_speed_mps", "arrival_delta_s",
             "passer_behind_m", "passer_gain_mps"]
GEOMETRY = [[80.58800927359857, 71.41498320356104], [88.58800927359857, 79.41505730942389],
            [96.58800927359857, 87.41512510225425]]


def domain(scene, level):
    i = LEVELS.index(level)
    if scene in (HW, HW_ALT):
        gap = [(9, 29), (13, 36), (7, 24), (17, 42), (7, 19)][i]
        rear = [(16, 52), (22, 60), (12, 42), (26, 67), (10, 35)][i]
        return [(22, 31), (32, 61), (4, 8), gap, (0.2, 1.8), rear, (2, 7)]
    delta = [(0.3, 3.5), (0.9, 4.4), (-0.45, 2.6), (1.5, 5.2), (-0.9, 1.7)][i]
    return [(22, 43), (7, 11), (7, 12), delta, (12, 31) if scene == MD else (-32, -12), (1, 5)]


def native_key(scene, row):
    side, *x = row
    if scene in (HW, HW_ALT):
        v, lead, closing, gap, delay, rear, gain = x
        return (side, v, lead, v-closing, gap, delay, rear, v+gain)
    d, v, u, dt, behind, dv = x
    return (side, d, round(u*(d/v+dt), 2), v, u, round(d+behind, 2), round(v+dv, 2))


def feasible(scene, row):
    if scene in (HW, HW_ALT):
        _, v, lead, closing, gap, delay, rear, gain = row
        return (lead-gap >= 12 and rear/gain > 1.5 and v+gain <= 38
                and (scene == HW_ALT or gap/closing > 1.35))
    route, d, other, v, u, adj, speed = native_key(scene, row)
    e, t = GEOMETRY[route]
    # Keep the ramp car on the branch or straight apron before lateral onset.
    return 17 <= other <= t-4 and 5 <= e-adj <= 190 and 5 <= e-d and abs(d-adj) >= 12


def draw(scene, level, count, seed, excluded):
    rng = np.random.default_rng(seed)
    seen = set(excluded)
    groups = ["left", "right"] if scene in (HW, HW_ALT) else [0, 1, 2]
    bounds = np.rint(np.array(domain(scene, level))*100).astype(int)
    rows = []
    for attempt in range(100*count):
        x = rng.integers(bounds[:, 0], bounds[:, 1]+1)/100
        row = [groups[len(rows) % len(groups)], *x.tolist()]
        key = native_key(scene, row)
        if key not in seen and feasible(scene, row):
            seen.add(key)
            rows.append(row)
            if len(rows) == count:
                return rows, attempt+1-count
    raise RuntimeError("Physical domain exhausted")


def pilot_design():
    banks = {}
    # Old single-ramp coordinates also excluded on their native five-dimensional projection.
    from experiments.collection.interactive.metadrive_scenes import conflict_to_rollout
    from experiments.storage import read_json
    legacy = read_json(ROOT/"results/atbd/interactive/pilot/pilot_blacklist.json")
    sparse = read_json(ROOT/"results/atbd/sparse_island/pilot_blacklist.json")
    old = {tuple(round(float(z), 2) for z in conflict_to_rollout("ramp_merge_conflict", c))
           for c in legacy["ramp_merge_conflict"]}
    old.update(map(tuple, sparse["phase_s_physical_keys"]["wide_ramp_merge"]))
    seen = set()
    for j, scene in enumerate(NAMES):
        banks[scene] = {}
        for i, level in enumerate(LEVELS):
            seed = 67001 + 100*j + i
            rows, rejected = draw(scene, level, 200, seed, seen)
            for row in rows:
                key = native_key(scene, row)
                if key[:5] in old or key in seen:
                    raise ValueError("Prior coordinate in pilot")
                seen.add(key)
            banks[scene][level] = dict(seed=seed, bounds=domain(scene, level),
                                       rejected=rejected, coordinates=rows)
    return banks


def register():
    plan = ROOT/"docs/paper_revision_consensus.md"
    return freeze(OUT/"registration.json", dict(
        scope="blind pilot screening only, bank and method digests frozen separately before use",
        plan_sha256=sha256_file(plan), design_sha256=sha256_file(Path(__file__)),
        pilot_order=[[HW, HW_ALT], [MD, MD_ALT]], history=[HW_H, MD_H], candidates=[HW_T, MD_T],
        pending_qualification=["Frenet", "CBF-QP", "ippo_inter", "cl_inter"],
        fields=[["side", *HW_FIELDS], ["route", *MD_FIELDS]], resolution=0.01,
        strata="round robin left/right or 0/1/2, inclusive integer ticks, PCG64 rejection",
        clocks_hz=[[20, 5], [50, 10]], horizon_s=[10, 15], SrS_conflicts_m=GEOMETRY,
        highway="bumper gaps. lead and merger at ego minus closing. quintic 2 s into center "
                "from side after delay. opposite rear constant. Alternate merger starts at ego "
                "speed and brakes at 4 m/s^2 after delay+1 s with 0.5 s ramp",
        metadrive="SrS lane 2, ramp distance rounded to cm at constant arrival delta, "
                  "passer lane 1 signed distance behind ego, alternate ahead, route speed tracking",
        gate="200 per ADS. max 9 offroad noncollision, 3 early <=1s. no unattributed events. "
             "1..50 history union. core 6..19 in >=3 targets >=2 independent lineages. "
             "20..32 adjacent, 3..5 only prequalified CBF-QP. Require valid interactions.",
        adjustment="base. if too many (union>50 or more targets >19 than <6) open else tight. "
                   "second use open_more/tight_more with same rule on latest counts. "
                   "physical faults require diagnosis first. then alternate. "
                   "MD expert >40 and union>50 swap with qualified IPPO once before adjustment",
        priority="core count then independent lineages then exposed roles then registered order",
        blacklist="all design coordinates including unused levels", banks=pilot_design(),
        bank_sizes=[800, 1200], active=180, common=20, fixed=[5,10,20,40,50,60,100], seeds=SEEDS,
        feedback="native ego collision and full trajectory normalized RSS minimum",
        controls=["HRT-JF Risk-UCB", "strict target", "GP50", "standardized pooled", "RGPE-Mean",
                  "static", "ScenarioFuzz", "random", "RSS factorial", "frozen", "joint greedy"],
        training="coordinate-disjoint and lineage-grouped history holdout only",
        primary="AURC 21..180 HRT-JF vs strict and GP50 per platform. Holm across 4. "
                "ADS block bootstrap seed 202 n=10000. RQ2 factorial main and interaction "
                "AURC by platform separate Holm family of 6. Other endpoints descriptive."))


if __name__ == "__main__":
    register()
