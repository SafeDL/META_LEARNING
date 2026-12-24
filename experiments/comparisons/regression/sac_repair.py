"""Continuous-action safety updates and qualification on off-suite development cases."""

import gzip
import hashlib
import io
import pickle
import random
import time
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from controllers.highway.continuous_sac import create
from experiments.protocol import ROOT, episode_duration
from experiments.collection.public_ads.continuous_sac import CONFIGURATION, _save_checkpoint
from experiments.qualification import DEVELOPMENT_COURSES, qualify, verify_course_evidence
from experiments.comparisons.regression.dqn_learning import STEPS, ordinary_courses, retains_skills
from experiments.comparisons.regression.execution import checkpoint_identity
from experiments.storage import freeze, read_json, write_json
from driving_envs.highway.collision_env import execute
from driving_envs.highway.continuous_env import ContinuousDrivingEnv
from driving_envs.highway.repair_env import RepairEnv, physical_coordinate


class ContinuousRepairEnv(RepairEnv):
    _observation = ContinuousDrivingEnv._observation

    def __init__(self, current, historical, excluded, ordinary_reserved):
        if any(physical_coordinate(s) in excluded for s in (*current, *historical)):
            raise ValueError("A protected coordinate entered the paid reset curriculum")
        super().__init__(current, historical, excluded | ordinary_reserved, preparation=not historical)
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.inherited_reset_rng = None

    def reset(self, *, seed=None, options=None):
        if self.inherited_reset_rng is not None:
            self.restore_random_state(self.inherited_reset_rng)
            self.inherited_reset_rng = None
            seed = None
        _, info = super().reset(seed=seed, options=options)
        return self._observation(self.world.visible_world()), info

    def step(self, action):
        self.transitions[self.active_category] += 1
        return ContinuousDrivingEnv.step(self, action)


def rng_state(model):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None,
                action=model.action_space.np_random.bit_generator.state)


def restore_rng(model, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], model.device)
    model.action_space.np_random.bit_generator.state = state["action"]


def continue_sac(parent, env, device, *, continuation=None):
    model = SAC.load(parent, env=env, device=device)
    if (model.gamma != CONFIGURATION["gamma"] or model.tau != CONFIGURATION["tau"]
            or model.learning_rate != CONFIGURATION["learning_rate"] or model.buffer_size != CONFIGURATION["buffer_size"]
            or model.batch_size != CONFIGURATION["batch_size"] or model.ent_coef != CONFIGURATION["ent_coef"]
            or model.log_ent_coef is None or model.ent_coef_optimizer is None or model.n_envs != 1):
        raise ValueError("SAC continuation differs from its qualified training configuration")
    if continuation is None:
        warmup = CONFIGURATION["learning_starts"]
        model.set_random_seed(CONFIGURATION["seed"])
    else:
        path = ROOT / continuation["path"]
        if checkpoint_identity(path) != continuation["sha256"]:
            raise ValueError("SAC replay or RNG continuation changed")
        with gzip.open(path, "rb") as zipped, io.BufferedReader(zipped) as stream:
            state = pickle.load(stream)
            if state["checkpoint_sha256"] != checkpoint_identity(parent):
                raise ValueError("SAC replay is not from the selected parent")
            model.load_replay_buffer(stream)
        env.inherited_reset_rng = state["reset_rng"]
        restore_rng(model, state["rng"])
        warmup = 0
    model.learning_starts = model.num_timesteps + warmup
    return model, warmup


def save_continuation(model, env, path, identity):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as zipped, io.BufferedWriter(zipped) as stream:
        pickle.dump(dict(checkpoint_sha256=identity, reset_rng=env.curriculum_state()["rng"],
                         rng=rng_state(model)), stream)
        model.save_replay_buffer(stream)
    temporary.replace(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": checkpoint_identity(path)}


def skills(path, digest):
    courses = ordinary_courses("development")
    rows = qualify(lambda: create(path, digest=digest), courses=courses)["courses"]
    return [dict(row, scenario_id=c.scenario.scenario_id) for row, c in zip(rows, courses, strict=True)]


def outcomes(path, digest, cases):
    rows = []
    for case in cases:
        response = execute(create(path, digest=digest), case,
                           environment_seed=81001, duration_s=episode_duration(case.kind)).feedback
        rows.append(dict(scenario_id=case.scenario_id, collision=response.collision,
                         violations=list(response.safety.violations)))
    return rows


def rank(rows):
    return sum(r["collision"] for r in rows), sum(bool(r["violations"]) for r in rows)


def retain_without_failures(parent, continuation, qualification_dir, paid, directory):
    if not paid or any(row["feedback"]["collision"] for row in paid):
        raise ValueError("Fixed SAC carry-forward requires a complete nonempty zero-collision source")
    observations = [(row["scenario"]["scenario_id"], row["checkpoint_sha256"],
                     row["feedback"]["collision"]) for row in paid]
    parent_sha = checkpoint_identity(parent)
    if any(row["checkpoint_sha256"] != parent_sha for row in paid):
        raise ValueError("Zero-failure source was measured on another SAC")
    evidence = verify_course_evidence(qualification_dir)
    spec = dict(parent_sha256=parent_sha, reason="no_paid_failure", inherited=continuation,
                parent_qualification=qualification_dir.relative_to(ROOT).as_posix(),
                parent_evidence_sha256=checkpoint_identity(qualification_dir / "course_evidence.json"),
                paid_rows=len(paid), paid_collisions=0,
                paid_observations_sha256=hashlib.sha256(repr(observations).encode()).hexdigest())
    freeze(directory / "training_protocol.json", spec)
    freeze(directory / "training.json", dict(
        reason="no_paid_failure", path=parent.relative_to(ROOT).as_posix(), checkpoint_sha256=parent_sha,
        continuation=continuation, step=0, actual_online_steps=0, warmup=0, gradient_updates=0,
        qualification=dict(qualified=evidence["qualified"], courses=evidence["courses"]),
        qualification_path=spec["parent_qualification"], candidates=[], elapsed_s=0.))
    return check_round(directory, parent)


def check_round(directory, parent):
    report = read_json(directory / "training.json")
    spec = read_json(directory / "training_protocol.json")
    selected = ROOT / report["path"]
    if spec.get("reason") == "no_paid_failure":
        qualifier = ROOT / spec["parent_qualification"]
        evidence = verify_course_evidence(qualifier)
        if (report["reason"] != spec["reason"] or spec["parent_sha256"] != checkpoint_identity(parent)
                or report["checkpoint_sha256"] != spec["parent_sha256"] or selected != parent
                or spec["paid_rows"] <= 0 or spec["paid_collisions"] != 0
                or report["continuation"] != spec["inherited"] or report["qualification_path"] != spec["parent_qualification"]
                or checkpoint_identity(qualifier / "course_evidence.json") != spec["parent_evidence_sha256"]
                or not evidence["qualified"] or report["qualification"]["courses"] != evidence["courses"]
                or any(report[k] != 0 for k in ("step", "actual_online_steps", "gradient_updates", "warmup"))):
            raise ValueError("Unsupported zero-failure SAC carry-forward")
        return report
    proof = verify_course_evidence(directory / "qualification")
    baseline = best = rank(report["parent_outcomes"])
    chosen_step, chosen_digest = 0, spec["parent_sha256"]
    for candidate in report["candidates"]:
        score = rank(candidate["outcomes"])
        retained = retains_skills(report["parent_skills"], candidate["skills"])
        eligible = (candidate["development_courses"]["qualified"] and retained
                    and score[0] < baseline[0] and score[1] <= baseline[1] and score < best)
        if (list(score) != candidate["rank"] or retained != candidate["retains_skills"]
                or eligible != ("formal" in candidate)):
            raise ValueError("SAC development eligibility does not reproduce")
        if eligible and candidate["formal"]["qualified"]:
            formal = verify_course_evidence(directory / "screened" / str(candidate["step"]))
            if formal["courses"] != candidate["formal"]["courses"]:
                raise ValueError("Selected SAC candidate capability evidence changed")
            best, chosen_step, chosen_digest = score, candidate["step"], candidate["checkpoint_sha256"]
    if (spec["parent_sha256"] != checkpoint_identity(parent)
            or report["checkpoint_sha256"] != checkpoint_identity(selected)
            or not proof["qualified"] or proof["courses"] != report["qualification"]["courses"]
            or [r["step"] for r in report["candidates"]] != list(STEPS)
            or (chosen_step, chosen_digest) != (report["step"], report["checkpoint_sha256"])
            or report["actual_online_steps"] != STEPS[-1]
            or sum(report["curriculum"]["transitions"].values()) != STEPS[-1]
            or report["gradient_updates"] != STEPS[-1] - report["warmup"]
            or (report["step"] == 0) != (selected == parent)):
        raise ValueError("Invalid SAC release or training/qualification evidence")
    permitted = {row["scenario_id"] for row in (*spec["current"], *spec["historical"])}
    if not set(report["curriculum"]["reset_points"]) <= permitted:
        raise ValueError("SAC trained on an unpaid failure coordinate")
    if report["continuation"] and checkpoint_identity(ROOT / report["continuation"]["path"]) != report["continuation"]["sha256"]:
        raise ValueError("Invalid SAC continuation snapshot")
    return report


def train_round(parent, continuation, current, historical, selection, excluded, ordinary_reserved, directory, device):
    identity = checkpoint_identity(parent)
    freeze(directory / "training_protocol.json", dict(
        parent_sha256=identity, inherited=continuation, current=[asdict(s) for s in current],
        historical=[asdict(s) for s in historical], selection=[asdict(s) for s in selection],
        excluded_parameters_sha256=hashlib.sha256(repr(sorted(excluded)).encode()).hexdigest(),
        ordinary_reservations_sha256=hashlib.sha256(repr(sorted(ordinary_reserved)).encode()).hexdigest(),
        device=device, sac=CONFIGURATION, steps=STEPS, seed=CONFIGURATION["seed"],
        criterion="retained_skills_five_development_courses_fewer_collisions_nonincreasing_violations_five_formal_courses",
    ))
    if (directory / "training.json").is_file():
        return check_round(directory, parent)
    # An interrupted update must not silently consume a second fixed training budget.
    attempt = directory / "training_attempt.json"
    with attempt.open("x", encoding="utf-8") as claim:
        claim.write('{"status":"started"}')
    started = time.perf_counter()
    parent_skills = skills(parent, identity)
    parent_outcomes = outcomes(parent, identity, selection)
    baseline = best = rank(parent_outcomes)
    env = ContinuousRepairEnv(current, historical, excluded, ordinary_reserved)
    checks, previous, selected_step = [], 0, 0
    chosen, chosen_state = parent, continuation
    try:
        model, warmup = continue_sac(parent, env, device, continuation=continuation)
        base_steps, base_updates = model.num_timesteps, model._n_updates
        for step in STEPS:
            model.learn(total_timesteps=step - previous, reset_num_timesteps=False, log_interval=None)
            previous = step
            if model.num_timesteps - base_steps != step:
                raise ValueError("SAC training exceeded its fixed update step")
            candidate = directory / "candidate.pt"
            _save_checkpoint(model, candidate)
            digest = checkpoint_identity(candidate)
            # Loading an SB3 controller for evaluation resets process-wide PRNGs.
            state = rng_state(model)
            candidate_skills = skills(candidate, digest)
            developing = qualify(lambda: create(candidate, digest=digest), courses=DEVELOPMENT_COURSES)
            observed = outcomes(candidate, digest, selection)
            score = rank(observed)
            check = dict(step=step, checkpoint_sha256=digest, skills=candidate_skills,
                         development_courses=developing, outcomes=observed, rank=score,
                         retains_skills=retains_skills(parent_skills, candidate_skills))
            if (developing["qualified"] and check["retains_skills"] and score[0] < baseline[0]
                    and score[1] <= baseline[1] and score < best):
                formal = qualify(lambda: create(candidate, digest=digest),
                                 save_root=directory / "screened" / str(step))
                check["formal"] = formal
                if formal["qualified"]:
                    best, selected_step = score, step
                    chosen = directory / "policy.pt"
                    candidate.replace(chosen)
                    restore_rng(model, state)
                    chosen_state = save_continuation(model, env, directory / "continuation.pkl.gz", digest)
            restore_rng(model, state)
            checks.append(check)
        digest = checkpoint_identity(chosen)
        proof = qualify(lambda: create(chosen, digest=digest), save_root=directory / "qualification")
        if not proof["qualified"]:
            raise ValueError("Published SAC failed the five formal driving courses")
        candidate.unlink(missing_ok=True)
        update_count = model._n_updates - base_updates
        if update_count != STEPS[-1] - warmup:
            raise ValueError("Observed SAC optimizer updates departed from its registered frequency")
        write_json(directory / "training.json", dict(
            path=chosen.relative_to(ROOT).as_posix(), checkpoint_sha256=digest, continuation=chosen_state,
            step=selected_step, actual_online_steps=STEPS[-1], warmup=warmup, gradient_updates=update_count,
            parent_skills=parent_skills, parent_outcomes=parent_outcomes, candidates=checks,
            qualification=proof, curriculum=env.curriculum_state(), elapsed_s=time.perf_counter() - started))
        report = check_round(directory, parent)
        attempt.unlink()
        return report
    finally:
        env.close()
