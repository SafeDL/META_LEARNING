"""Continue DQN on paid failures while rehearsing successful general driving skills."""

import argparse
import gzip
import hashlib
import io
import random
import time
from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from functools import partial

import numpy as np
import torch
from scipy.stats import qmc
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.nn import functional as F

from controllers.highway.decision_interface import DecisionInterface
from controllers.highway.learning import ACTION_INTERFACE, DiscreteDriver
from controllers.highway.train import ModelController
from driving_envs.highway.collision_env import CollisionWorld, execute
from driving_envs.highway.repair_env import RepairEnv
from experiments.comparisons.regression.execution import checkpoint_identity
from experiments.comparisons.regression.fixed_inputs import (
    VERSION_DIRECTORIES,
    reference_protocol_path,
)
from experiments.comparisons.regression.preflight import DQN_CHECKPOINTS
from experiments.comparisons.regression.protocol import (
    DQN_WARMUP,
    TRAINING_STEPS,
    numeric_coordinate,
    repair_subset,
    sample_block,
)
from experiments.formal_scenarios import FREE_BOUNDS, coordinate_stream, development_coordinates
from experiments.parallel import COLLECTION_WORKERS, initialize_worker
from experiments.protocol import ROOT
from experiments.qualification import (
    COURSES,
    DEVELOPMENT_COURSES,
    course_result,
    qualify,
    verify_course_evidence,
)
from experiments.scenarios import DOMAINS
from experiments.schema import Scenario
from experiments.source_registration import maintained_path
from experiments.storage import freeze, read_json

STUDY = ROOT / "results/dqn_continual_learning"
STRATIFIED = STUDY / "base/development/stratified_rehearsal"
CURRICULUM = STUDY / "base/development/driving_curriculum"
REPAIRS = STUDY / "policy_regression"
REPLAY_BUFFER = "replay.pkl.gz"
STEPS = (8192, 16384, 32768, 65536, 98304, TRAINING_STEPS)
SPLITS = {"training": (128, 75101), "selection": (64, 75103), "blind_base": (128, 75107),
          **{f"blind_R{i}": (64, 75109 + 2 * i) for i in range(4)}}


def driving_outcomes(model, scenes):
    collisions, violations = [], []
    for scene in scenes:
        policy = DecisionInterface(ModelController(model))
        feedback = execute(policy, scene, environment_seed=81001).feedback
        if feedback.collision:
            collisions.append(scene.scenario_id)
        if feedback.safety.violations:
            violations.append(scene.scenario_id)
    return {"collisions": collisions, "violations": violations}


def used_coordinates(kind):
    excluded = set(development_coordinates(kind))
    for split in ("history", "target"):
        excluded.update(tuple(r["independent"][n] for n in FREE_BOUNDS[kind]) for r in coordinate_stream(kind, split))
    reference = read_json(reference_protocol_path(kind))
    for block in [reference["history"], *reference["candidates"]]:
        excluded.update(numeric_coordinate(Scenario(**r)) for r in block)
    # Exclude the deterministic first-round diagnostic blocks (seeds 73121 and 73123).
    sample_block(kind, 64, 73121, excluded, "repair_selection")
    sample_block(kind, 128, 73123, excluded, "repair_holdout")
    return excluded


def register_cases():
    path = STUDY / "coordinates.json"
    registered = {}
    for kind in FREE_BOUNDS:
        excluded = used_coordinates(kind)
        registered[kind] = {key: [asdict(s) for s in sample_block(kind, size, seed, excluded, key)]
                            for key, (size, seed) in SPLITS.items()}
    return freeze(path, registered)


def register_stratified(first):
    registered = {}
    for kind in FREE_BOUNDS:
        excluded = used_coordinates(kind)
        for block in first[kind].values():
            excluded.update(numeric_coordinate(Scenario(**r)) for r in block)
        registered[kind] = [asdict(s) for s in sample_block(kind, 64, 75131, excluded, "stratified_confirmation")]
    return freeze(STRATIFIED / "coordinates.json", registered)


def cases(registered, split, kinds):
    return [Scenario(**s) for k in kinds for s in registered[k][split]]


def ordinary_courses(split):
    """Generate the five fixed driving tasks with independently varying physical parameters."""
    exponent, seed = {"training": (5, 75201), "development": (3, 75211), "confirmation": (3, 75221)}[split]
    courses = []
    for index, course in enumerate(DEVELOPMENT_COURSES):
        domain = DOMAINS[course.scenario.kind]
        names = list(domain.bounds)
        bounds = dict(domain.bounds)
        if course.lane_change or course.initial_rear_guard:
            for key in ("rear_gap_m", "rear_speed_mps", "adjacent_front_gap_m"):
                low, high = bounds[key]
                midpoint = (low + high) / 2
                upper = course.lane_change == (key != "rear_speed_mps")
                bounds[key] = (midpoint, high) if upper else (low, midpoint)
        sampler = qmc.Sobol(len(names), scramble=True, seed=seed + index * 100)
        for i, point in enumerate(sampler.random_base2(exponent)):
            params = {n: round(bounds[n][0] + u * (bounds[n][1] - bounds[n][0]), 6)
                      for n, u in zip(names, point)}
            if course.name == "normal_following":
                params["event_time_s"] = course.duration_s
            scene = replace(course.scenario, scenario_id=f"ordinary:{split}:{course.name}:{i}", parameters=params)
            domain.validate(scene)
            courses.append(replace(course, scenario=scene))
    return courses


def register_curriculum(registered):
    groups = {key: ordinary_courses(key) for key in ("training", "development", "confirmation")}
    def coordinate(course):
        return course.scenario.kind, tuple(sorted(course.scenario.parameters.items()))
    seen = {coordinate(c) for c in (*COURSES, *DEVELOPMENT_COURSES, *legacy_rehearsal_courses())}
    for block in groups.values():
        for course in block:
            key = coordinate(course)
            if key in seen:
                raise ValueError("A driving course shares previous physical coordinates")
            seen.add(key)
    kind = "cut_in_onset"
    excluded = used_coordinates(kind)
    for block in registered[kind].values():
        excluded.update(numeric_coordinate(Scenario(**r)) for r in block)
    stratified = register_stratified(registered)
    excluded.update(numeric_coordinate(Scenario(**r)) for r in stratified[kind])
    return freeze(CURRICULUM / "coordinates.json", {
        "courses": {key: [asdict(c) for c in block] for key, block in groups.items()},
        "cut_in_onset": [asdict(s) for s in sample_block(kind, 64, 75231, excluded, "curriculum_confirmation")]})


def driving_skills(model, courses):
    results = qualify(lambda: ModelController(model), courses=courses)["courses"]
    return [{**row, "scenario_id": c.scenario.scenario_id} for row, c in zip(results, courses, strict=True)]


def retains_skills(parent, candidate):
    if [(r["course"], r["scenario_id"]) for r in parent] != [(r["course"], r["scenario_id"]) for r in candidate]:
        raise ValueError("Skill assessment requires paired physical courses")
    old = Counter(r["course"] for r in parent if r["passed"])
    new = Counter(r["course"] for r in candidate if r["passed"])
    return all(new[k] >= old[k] for k in old)


def rehearsal_indices(count, action_groups, device):
    if not action_groups:
        return torch.randint(count, (64,), device=device)
    uniform = torch.randint(count, (32,), device=device)
    quota, remainder = divmod(32, len(action_groups))
    groups = [indices[torch.randint(len(indices), (quota + (i < remainder),), device=device)]
              for i, indices in enumerate(action_groups)]
    return torch.cat([uniform, *groups])


def action_labels(driver, world, selected):
    """Use deployed controls and both persistent setpoints to identify equivalent actions."""
    outcomes = []
    for action in range(len(ACTION_INTERFACE["actions"])):
        candidate = copy(driver)
        command = candidate.command(action, world)
        outcomes.append((command, candidate.target_lane, candidate.target_speed))
    result = outcomes[selected]
    intent = 1 if result[1:] == (driver.target_lane, driver.target_speed) else selected
    return [value == result for value in outcomes], intent


def demonstration_loss(q_values, accepted):
    best = q_values.masked_fill(~accepted, -torch.inf).max(dim=1).values
    margins = torch.full_like(q_values, .8).masked_fill(accepted, 0.)
    return ((q_values + margins).max(dim=1).values - best).mean()


class RehearsalDQN(DQN):
    """One-step SB3 DQN with a large-margin loss on safe parent demonstrations."""

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "examples", "accepted_actions", "action_examples", "exploration_schedule"]

    def train(self, gradient_steps, batch_size=256):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with torch.no_grad():
                future = self.q_net_target(batch.next_observations).max(dim=1, keepdim=True).values
                target = batch.rewards + (1 - batch.dones) * self.gamma * future
            prediction = self.q_net(batch.observations).gather(1, batch.actions.long())
            sample = rehearsal_indices(len(self.examples), self.action_examples, self.device)
            q = self.q_net(self.examples[sample])
            imitation = demonstration_loss(q, self.accepted_actions[sample])
            loss = F.smooth_l1_loss(prediction, target) + imitation
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps


def legacy_rehearsal_courses():
    for course in DEVELOPMENT_COURSES:
        for offset in (-5, -3, 3, 5):
            params = dict(course.scenario.parameters)
            if course.scenario.kind == "front_brake":
                params["gap_m"] += offset
                params["deceleration_mps2"] += .125 * offset
            else:
                params["lead_gap_m"] += offset
                params["adjacent_front_gap_m"] -= offset
            scene = replace(course.scenario, scenario_id=f"rehearsal:{course.name}:{offset}", parameters=params)
            yield replace(course, scenario=scene)


def rehearsal_examples(model, courses=None, *, physical_actions=False):
    observations, actions, records, masks, intents = [], [], [], [], []
    for course in legacy_rehearsal_courses() if courses is None else courses:
        scene = course.scenario
        world = CollisionWorld(scene, lane_centers=course.lane_centers,
                               duration_s=course.duration_s, environment_seed=75119)
        driver = DiscreteDriver()
        obs, act, accepted, effective = [], [], [], []
        try:
            while not world.terminal:
                visible = world.visible_world()
                obs.append(driver.observation(visible))
                act.append(int(model.predict(obs[-1], deterministic=True)[0]))
                if physical_actions:
                    mask, intent = action_labels(driver, visible, act[-1])
                    accepted.append(mask)
                    effective.append(intent)
                world.advance(driver.command(act[-1], visible))
            result = course_result(world, course)
        finally:
            world.close()
        if result["passed"]:
            observations.extend(obs)
            actions.extend(act)
            masks.extend(accepted)
            intents.extend(effective)
        records.append({"scene": asdict(scene), **result})
    if not actions:
        raise ValueError("No successful rehearsal trajectories for this parent")
    actions = torch.tensor(actions)
    accepted = torch.tensor(masks) if physical_actions else F.one_hot(actions, len(ACTION_INTERFACE["actions"])).bool()
    intents = torch.tensor(intents) if physical_actions else actions
    return torch.as_tensor(np.stack(observations)), actions, records, accepted, intents


def closed_loop_score(model, scenes):
    results = driving_outcomes(model, scenes)
    return {**results, "n": len(scenes)}


def save_training_point(model, env, directory):
    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory / "policy.zip")
    with gzip.open(directory / REPLAY_BUFFER, "wb", compresslevel=6) as compressed:
        with io.BufferedWriter(compressed) as replay:
            model.save_replay_buffer(replay)
    workers = env.env_method("curriculum_state")
    torch.save({"numpy": np.random.get_state(), "torch": torch.get_rng_state(), "python": random.getstate(),
                "actions": model.action_space.np_random.bit_generator.state,
                "environments": [s["rng"] for s in workers]}, directory / "random.pt")
    return {"sha256": checkpoint_identity(directory / "policy.zip"), "workers": workers,
            "optimizer_updates": model._n_updates, "environment_steps": model.num_timesteps,
            "replay_position": model.replay_buffer.pos, "replay_full": model.replay_buffer.full}


def certify_continuation(directory):
    report = read_json(directory.parent / "selection.json")
    expected = report["state"]
    if not report["step"] or checkpoint_identity(directory / "policy.zip") != expected["sha256"]:
        raise ValueError("A retained optimizer and buffer must belong to the selected checkpoint")
    model = DQN.load(directory / "policy.zip", device="cpu")
    with gzip.open(directory / REPLAY_BUFFER, "rb") as compressed:
        with io.BufferedReader(compressed) as replay:
            model.load_replay_buffer(replay)
    if (model.num_timesteps != expected["environment_steps"] or model._n_updates != expected["optimizer_updates"]
            or (model.replay_buffer.pos, model.replay_buffer.full) != (expected["replay_position"], expected["replay_full"])):
        raise ValueError("Selected network, optimizer or replay state differs from the training point")
    digest = hashlib.sha256()
    with gzip.open(directory / REPLAY_BUFFER, "rb") as replay:
        for block in iter(lambda: replay.read(1024 * 1024), b""):
            digest.update(block)
    return freeze(directory / "continuation.json", {
        "checkpoint_sha256": expected["sha256"],
        "replay_payload_sha256": digest.hexdigest(),
        "random.pt": hashlib.sha256((directory / "random.pt").read_bytes()).hexdigest(),
    })


def train_update(parent, directory, current, historical, selection, *, inherited=None, physical_actions=False):
    """Select an actual training point; unopened confirmation labels never enter this function."""
    parent_sha = checkpoint_identity(parent)
    specification = {"parent_sha256": parent_sha, "current": [asdict(s) for s in current],
                     "historical": [asdict(s) for s in historical], "selection": [asdict(s) for s in selection],
                     "training_steps": list(STEPS), "seed": 6119}
    if physical_actions:
        specification.update(
            rehearsal_sampling="32 uniform plus 32 stratified by actual target change",
            driving_courses={k: [asdict(c) for c in ordinary_courses(k)] for k in ("training", "development")},
            supervision="Equal control, next target lane and next target speed are equivalent",
        )
    freeze(directory / "protocol.json", specification)
    receipt = directory / "selection.json"
    if receipt.exists():
        report = read_json(receipt)
        path = directory / "selected/policy.zip" if report["step"] else parent
        if checkpoint_identity(path) != report["published_sha256"]:
            raise ValueError("Selected checkpoint differs from its frozen training receipt")
        return report
    started = time.perf_counter()
    initialize_worker()
    if inherited is not None:
        certify_continuation(inherited)
    teacher = DQN.load(parent, device="cpu")
    examples, actions, demos, masks, intents = rehearsal_examples(
        teacher, ordinary_courses("training") if physical_actions else None, physical_actions=physical_actions)
    dev_courses = ordinary_courses("development") if physical_actions else []
    dev_parent = driving_skills(teacher, dev_courses) if physical_actions else []
    original = closed_loop_score(teacher, selection)
    best = (len(original["collisions"]), len(original["violations"]))
    rank, step, state = best, 0, None
    results = []
    env = SubprocVecEnv([partial(RepairEnv, current, historical, set(), preparation=not historical)
                          for _ in range(8)], start_method="spawn")
    try:
        model = RehearsalDQN.load(parent, env=env, device="cpu", learning_rate=.00005, gamma=.99,
                                  buffer_size=200000, batch_size=256, train_freq=4, gradient_steps=1,
                                  target_update_interval=10000)
        model.examples, model.accepted_actions = examples, masks
        model.action_examples = ([torch.where(intents == a)[0] for a in intents.unique()]
                                 if physical_actions else [])
        start = model.num_timesteps
        if inherited is None:
            env.seed(6119)
            random.seed(6119)
            torch.manual_seed(6119)
            np.random.seed(6119)
            model.action_space.seed(6119)
        else:
            with gzip.open(inherited / REPLAY_BUFFER, "rb") as compressed:
                with io.BufferedReader(compressed) as replay:
                    model.load_replay_buffer(replay)
            rng = torch.load(inherited / "random.pt", map_location="cpu", weights_only=False)
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            model.action_space.np_random.bit_generator.state = rng["actions"]
            env._reset_seeds()
            for i, generator in enumerate(rng["environments"]):
                env.env_method("restore_random_state", generator, indices=i)
        warmup = DQN_WARMUP if inherited is None else 0
        model.learning_starts = start + warmup
        model.exploration_rate = .2 if warmup else .05
        model.exploration_schedule = lambda _: .05 + (.15 * max(0., 1 - max(
            0, model.num_timesteps - start - warmup) / 26214) if warmup else 0.)
        for limit in STEPS:
            model.learn(total_timesteps=start + limit - model.num_timesteps, reset_num_timesteps=False)
            capability = qualify(lambda: ModelController(model), courses=DEVELOPMENT_COURSES)
            row = {"step": limit, "capability": capability}
            if physical_actions:
                row["driving_skills"] = driving_skills(model, dev_courses)
            if capability["qualified"] and (not physical_actions or retains_skills(dev_parent, row["driving_skills"])):
                observed = closed_loop_score(model, selection)
                row["outcomes"] = observed
                score = len(observed["collisions"]), len(observed["violations"])
                if score[0] < best[0] and score[1] <= best[1] and score < rank:
                    state = save_training_point(model, env, directory / "selected")
                    rank, step = score, limit
            results.append(row)
            print(directory.name, limit, "courses", sum(r["passed"] for r in capability["courses"]),
                  "selected step", step, flush=True)
        report = {"parent_sha256": parent_sha, "parent_outcomes": original, "rehearsal": demos,
                  "rehearsal_examples": len(actions), "candidates": results, "step": step,
                  "state": state, "actual_online_steps": model.num_timesteps - start,
                  "gradient_updates": model._n_updates - teacher._n_updates,
                  "elapsed_s": time.perf_counter() - started,
                  "published_sha256": state["sha256"] if state else parent_sha}
        if physical_actions:
            report["parent_driving_skills"] = dev_parent
            report["physical_action_labels"] = {
                "original": actions.bincount(minlength=5).tolist(), "effective": intents.bincount(minlength=5).tolist(),
                "multiple_acceptable": int((masks.sum(1) > 1).sum())}
        return freeze(receipt, report)
    finally:
        env.close()


def confirm(parent_path, selected_path, scenes, directory):
    path = directory / "confirmation.json"
    identities = {"parent_sha256": checkpoint_identity(parent_path),
                  "selected_sha256": checkpoint_identity(selected_path)}
    if path.exists():
        saved = read_json(path)
        if any(saved[key] != value for key, value in identities.items()):
            raise ValueError("Confirmation belongs to different driving policies")
        for kind in {s.kind for s in scenes}:
            ids = {s.scenario_id for s in scenes if s.kind == kind}
            for arm in ("before", "after"):
                row = saved[arm][kind]
                if row["n"] != len(ids) or (set(row["collisions"]) | set(row["violations"])) - ids:
                    raise ValueError("Stored outcomes differ from the registered confirmation cases")
        if saved["capability"]["qualified"]:
            evidence = verify_course_evidence(directory / "qualification")
            if evidence["courses"] != saved["capability"]["courses"]:
                raise ValueError("Qualification results differ from the confirmation")
        return saved
    parent = DQN.load(parent_path, device="cpu")
    current = DQN.load(selected_path, device="cpu")
    capability = qualify(lambda: ModelController(current), save_root=directory / "qualification")
    after, before = {}, {}
    for kind in dict.fromkeys(s.kind for s in scenes):
        block = [s for s in scenes if s.kind == kind]
        before[kind] = closed_loop_score(parent, block)
        after[kind] = closed_loop_score(current, block)
    def count(rows, field):
        return sum(len(r[field]) for r in rows.values())

    return freeze(path, {
        **identities,
        "before": before, "after": after, "capability": capability,
        "passed": (capability["qualified"] and count(after, "collisions") < count(before, "collisions")
                   and count(after, "violations") <= count(before, "violations"))})


def train_base():
    initialize_worker()
    registered = register_cases()
    parent = DQN_CHECKPOINTS["parent"]
    directory = STUDY / "base"
    model = DQN.load(parent, device="cpu")
    training = cases(registered, "training", FREE_BOUNDS)
    feedback = directory / "training_feedback.json"
    if not feedback.exists():
        freeze(feedback, {"parent_sha256": checkpoint_identity(parent), **closed_loop_score(model, training)})
    recorded = read_json(feedback)
    if recorded["parent_sha256"] != checkpoint_identity(parent):
        raise ValueError("Base training failures belong to a different parent")
    hits = set(recorded["collisions"])
    # The blind base cohort is already frozen in the study coordinate registration.
    result = train_update(parent, directory, [s for s in training if s.scenario_id in hits], [],
                          cases(registered, "selection", FREE_BOUNDS))
    if result["step"]:
        final = confirm(parent, directory / "selected/policy.zip", cases(registered, "blind_base", FREE_BOUNDS), directory)
        print("base independent confirmation", final["passed"], flush=True)
    else:
        print("base has no qualified development improvement", flush=True)


def initial_repair_acceptance(directory, parent, selected, sealed):
    path = directory / "acceptance.json"
    courses = ordinary_courses("confirmation")
    identities = {"parent_sha256": checkpoint_identity(parent), "selected_sha256": sealed["selected_sha256"]}
    if path.exists():
        saved = read_json(path)
        course_ids = [(course.name, course.scenario.scenario_id) for course in courses]
        if (any(saved[key] != value for key, value in identities.items())
                or [(r["course"], r["scenario_id"]) for r in saved["before"]] != course_ids
                or [(r["course"], r["scenario_id"]) for r in saved["after"]] != course_ids
                or saved["passed"] != (sealed["passed"] and retains_skills(saved["before"], saved["after"]))):
            raise ValueError("Driving skill confirmation differs from the registered policies or paired courses")
        return saved
    before = driving_skills(DQN.load(parent, device="cpu"), courses)
    after = driving_skills(DQN.load(selected, device="cpu"), courses)
    return freeze(path, {**identities, "before": before, "after": after,
                         "passed": sealed["passed"] and retains_skills(before, after)})


def train_reference(kind, workers):
    from experiments.comparisons.regression.audit import verify_execution
    from experiments.comparisons.regression.fixed_inputs import paid_reference_records
    from experiments.comparisons.regression.queries import query_reference_round
    from experiments.comparisons.regression.run_fixed import collect_all

    initialize_worker()
    registered = register_cases()
    base = STUDY / "base"
    parent_state = base / "selected"
    parent = parent_state / "policy.zip"
    result = read_json(base / "confirmation.json")
    identity = checkpoint_identity(parent)
    if not result["passed"] or identity != result["selected_sha256"]:
        raise ValueError("Reference repair requires a confirmed new base policy")
    stratified = read_json(STRATIFIED / "cut_in_confirmation.json")
    curriculum = read_json(CURRICULUM / "cut_in_development.json")
    if (stratified["passed"] or stratified["parent_sha256"] != identity
            or curriculum["status"] != "no_development_gain" or len(curriculum["rounds"]) != 1
            or curriculum["rounds"][0]["sha256"] != identity or curriculum["rounds"][0]["selected_step"] != 0
            or curriculum["rounds"][0]["independent_gain"] is not None):
        raise ValueError("Physical-action repair requires the failed prior repair and an unopened confirmation cohort")
    register_curriculum(registered)
    if kind != "cut_in_onset" and not read_json(
            REPAIRS / "cut_in_onset/reference/prepared_policy/acceptance.json")["passed"]:
        raise ValueError("The cut-in repair must pass independent confirmation first")
    root = REPAIRS / kind / "reference"
    protocol = read_json(reference_protocol_path(kind))
    jobs = [(parent, Scenario(**row), root / "history/parent" / f"{i:04d}.json.gz", "history", "dqn")
            for i, row in enumerate(protocol["history"])]
    missing = [job for job in jobs if not job[2].exists()]
    if missing:
        collect_all(missing, workers, f"{kind} new base history")
    old = []
    for _, scene, path, _, _ in jobs:
        row = read_json(path)
        verify_execution(row, asdict(scene), result["selected_sha256"])
        if row["feedback"]["collision"]:
            old.append(scene)
    current, historical = repair_subset(old), []
    rounds = []
    for iteration in range(4):
        version = f"R{iteration}"
        if not current:
            return freeze(root / "chain.json", {"status": "no_paid_failure", "rounds": rounds})
        directory = root / VERSION_DIRECTORIES[version]
        row = train_update(parent, directory, current, historical, cases(registered, "selection", [kind]),
                           inherited=parent_state, physical_actions=True)
        state = directory / "selected" if row["step"] else parent_state
        selected = state / "policy.zip"
        if iteration == 0 and kind == "cut_in_onset" and not row["step"]:
            return freeze(root / "chain.json", {"status": "no_development_gain", "rounds": [{
                "version": version, "selected_step": 0, "checkpoint": selected.relative_to(ROOT).as_posix(),
                "sha256": checkpoint_identity(selected), "independent_gain": None}]})
        if iteration > 0:
            path = directory / "release.json"
            if path.exists():
                sealed = read_json(path)
                if sealed["selected_sha256"] != checkpoint_identity(selected):
                    raise ValueError("Released weights differ from their driving evidence")
            else:
                model = DQN.load(selected, device="cpu")
                capability = qualify(lambda: ModelController(model), save_root=directory / "qualification")
                sealed = freeze(path, {"selected_sha256": checkpoint_identity(selected),
                                       "capability": capability, "passed": None})
        else:
            cohort = CURRICULUM if kind == "cut_in_onset" else STRATIFIED
            scenes = [Scenario(**r) for r in read_json(cohort / "coordinates.json")[kind]]
            freeze(directory / "confirmation_inputs.json", {
                "parent_sha256": row["parent_sha256"], "selected_sha256": row["published_sha256"],
                "scenes": [asdict(scene) for scene in scenes],
            })
            sealed = confirm(parent, selected, scenes, directory)
            acceptance = initial_repair_acceptance(directory, parent, selected, sealed)
            sealed = {**sealed, "passed": acceptance["passed"]}
        rounds.append({"version": version, "selected_step": row["step"],
                       "checkpoint": selected.relative_to(ROOT).as_posix(),
                       "sha256": sealed["selected_sha256"], "independent_gain": sealed["passed"]})
        print(kind, version, "independent gain", sealed["passed"], flush=True)
        if not sealed["capability"]["qualified"]:
            return freeze(root / "chain.json", {"status": "unqualified", "rounds": rounds})
        if kind == "cut_in_onset" and iteration == 0 and not sealed["passed"]:
            return freeze(root / "chain.json", {"status": "no_independent_gain", "rounds": rounds})
        if iteration == 3:
            break
        parent, parent_state = selected, state
        pool = [Scenario(**s) for s in protocol["candidates"][iteration]]
        previous = root / "random/queries" / f"result_{iteration + 1}.json"
        if not previous.exists():
            query_reference_round(pool, protocol["initial_indices"], selected, root / "random/queries",
                                  iteration=iteration + 1, execution_root=root, policy="dqn")
        rounds[-1]["query_root"] = root.relative_to(ROOT).as_posix()
        records = paid_reference_records(root, protocol, iteration + 1, sealed["selected_sha256"])
        historical = repair_subset(old)
        current = [Scenario(**r["scenario"]) for r in records if r["feedback"]["collision"]]
        old.extend(current)
    chain = root / "chain.json"
    expected = {"status": "complete", "rounds": rounds}
    if not chain.exists():
        return freeze(chain, expected)
    saved = read_json(chain)
    registered = {
        **saved,
        "rounds": [
            {key: maintained_path(value) if key in ("checkpoint", "query_root") else value
             for key, value in entry.items()}
            for entry in saved["rounds"]
        ],
    }
    if registered != expected:
        raise ValueError(f"Registered DQN repair chain changed: {chain}")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-actions", choices=FREE_BOUNDS,
                        help="Continue a scene with deployed action-equivalence labels")
    parser.add_argument("--workers", type=int, default=COLLECTION_WORKERS, help="Native history collection processes")
    options = parser.parse_args()
    if options.physical_actions:
        train_reference(options.physical_actions, options.workers)
    else:
        train_base()
