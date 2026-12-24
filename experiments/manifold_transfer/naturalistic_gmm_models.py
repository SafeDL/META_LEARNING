"""History-only priors and public ScenarioFuzz graphs for the naturalistic bank.

Use the data interpreter with -B -m experiments.manifold_transfer.naturalistic_gmm_models
and one of {m6,m4,graph} SCENE, in separate processes. Run verify after all fits.
"""
import argparse
import os
import sys
import time
from dataclasses import asdict, replace
from functools import partial
from itertools import combinations, pairwise
from pathlib import Path


def deny_target(event, args):
    """Protect target files even during imports, before selecting a historical subset."""
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        parts = Path(os.fsdecode(args[0]).casefold()).parts
        if ("banks" in parts and "target" in parts) or "bank_summary.json" in parts:
            raise PermissionError(args[0])


if __name__ == "__main__":
    sys.addaudithook(deny_target)


import numpy as np
import torch

from experiments.costs import PeakMemory
from experiments.domain import Domain
from experiments.low_rate.selection import static_prior
from experiments.parallel import initialize_worker
from experiments.rss import measurement_contract
from experiments.schema import Scenario
from experiments.source_registration import source_contract_matches
from experiments.storage import freeze, read_json, sha256_file
from driving_envs.metadrive.scenario.route_geometry import RoutePolyline
from testing_methods.baselines import recent, rgpe
from testing_methods.common.response import ResponseArchive, archive_fingerprints
from testing_methods.history_transfer import joint_learning
from testing_methods.history_transfer.joint_likelihood import MarginScale, build_sources
from testing_methods.history_transfer.training import DEFAULT

from . import naturalistic_gmm as gmm
from . import naturalistic_gmm_bank as bank
from . import naturalistic_gmm_scenes as scenes

MODELS = gmm.OUT / "models"
SUMMARY = MODELS / "summary.json"
SOURCES = {"m6": bank.HISTORY, "m4": ("target_linear_mpc", "md_ppo_expert", "copo_inter", "ippo_inter")}
BRANCHES = {"m6": ("joint", "collision"), "m4": ("joint",)}
ARMS = ("hyperbo", "atslg")
CONFIG = replace(DEFAULT, budget=180)
BOUNDS = {
    **gmm.BOUNDS,
    gmm.LVD: [(10, 15.5), (5.5, 46.5), (4.5, 17.5), (1, 6.5), (-38, 38), (6.5, 18)],
    gmm.CUT: [(10.5, 15.8), (2.5, 42), (5.5, 17.5), (1, 4), (-35, 35), (6.5, 18)],
}
FIELDS = {
    **gmm.FIELDS,
    gmm.LVD: ("ego_speed_mps", "lead_gap_m", "lead_speed_mps", "decel_mps2",
              "adj_offset_m", "adj_speed_mps"),
    gmm.CUT: ("ego_speed_mps", "cutin_gap_m", "cutin_speed_mps", "lateral_duration_s",
              "opposite_offset_m", "opposite_speed_mps"),
}
ROOT = bank.ROOT
RESULTS = ROOT / "results"
PUBLIC = {ROOT / bank.REG, ROOT / gmm.MODELS}


def history_inputs(scene, subset):
    return {ROOT / bank.BANKS / scene / "history" / name / file
            for name in SOURCES[subset] for file in ("trials.json.gz", "resources.json")}


def historical_io(event, args, *, allowed=None, output=MODELS, reads=None):
    """Deny target and other result files, including aliases, bytes paths and os.open."""
    if event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if not path.is_relative_to(RESULTS):
        if (path.is_relative_to(ROOT / "natural_dataset")
                or "results" in path.as_posix().casefold().split("/")):
            raise PermissionError(path)
        deny_target(event, args)
        return
    if path.is_relative_to(ROOT / output):
        return
    if allowed is None:
        allowed = PUBLIC | set().union(*(history_inputs(s, "m6") for s in gmm.SCENES))
    if (path not in allowed or event != "open"
            or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)):
        raise PermissionError(path)
    if reads is not None:
        reads.add(path)


def public(reg, scene, stage):
    bounds = dict(zip(FIELDS[scene], BOUNDS[scene], strict=True))
    domain = Domain(bounds, dict.fromkeys(bounds, .01),
                    {"variant": tuple(map(str, range(scenes.VARIANTS[scene])))})
    cases = []
    for i, c in enumerate(reg["plans"][scene][stage]["cases"]):
        variant, *params = c["row"]
        cases.append(Scenario(f"{scene}/{stage}/{i:04d}", scene, dict(zip(bounds, params, strict=True)),
                              {"variant": str(variant)}))
    x = domain.features(cases)
    if (len(cases) != bank.SIZES[stage] or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
            or len({s.coordinate() for s in cases}) != len(cases)):
        raise ValueError("Invalid public domain")
    return domain, cases


def archives(reg, scene, subset):
    token = sha256_file(bank.REG)
    if (reg["history"] != list(bank.HISTORY) or reg["models_sha256"] != sha256_file(gmm.MODELS)
            or not source_contract_matches(reg["code_sha256"], bank.code_hashes())):
        raise ValueError("Changed bank inputs")
    domain, cases = public(reg, scene, "history")
    rows = reg["plans"][scene]["history"]["cases"]
    history = []
    for name in SOURCES[subset]:
        directory = bank.BANKS / scene / "history" / name
        receipt = read_json(directory / "resources.json")
        path = directory / "trials.json.gz"
        if (receipt["registration"] != token or receipt["ads"] != name or receipt["scene"] != scene
                or receipt["stage"] != "history" or receipt["n"] != len(cases)
                or sha256_file(path) != receipt["trials_sha256"]):
            raise ValueError(("Changed history", scene, name))
        records = read_json(path)
        for i, (r, case) in enumerate(zip(records, rows, strict=True)):
            bank.check_trial(r, token, scene, "history", name, i, case)
        contract = dict(bank=token, trials=receipt["trials_sha256"], geometry=reg["maps"][scene],
                        actor=reg["weights_sha256"].get(name))
        history.append(ResponseArchive(
            name, name, name, "history", cases, np.array([r["collision"] for r in records]),
            np.array([[r["min_clearance_m"], np.inf] for r in records]), domain=domain,
            provenance=dict(contract=contract, record_ids=[r["trace_sha256"] for r in records]),
            rss_margin=np.array([r["rss"] for r in records]), rss_contract=measurement_contract()))
    return history


def polyline(data):
    return RoutePolyline(tuple(map(tuple, data["lanes"])), np.asarray(data["xy"]),
                         np.asarray(data["arc"]), tuple(data["ends"]))


def naturalistic_graph(case, routes):
    """Build road, actor and directed line graphs using only the registered map and scheduled motions."""
    from testing_methods.baselines.scenario_fuzz.graphs import ScenarioGraph

    scene = case.kind
    if scene != routes["scene"] or routes["roles"] != ["ego", *scenes.ROLES[scene]]:
        raise ValueError("Wrong public map or roles")
    variant = case.categories["variant"]
    design = routes["variants"][variant]
    paths = [polyline(d) for d in design["paths"]]
    row = [int(variant), *(case.parameters[k] for k in FIELDS[scene])]
    stations = design["stations"]
    poses = scenes.placements(scene, row, stations)
    ref = stations[0][0] if stations else scenes.START
    origin = paths[0].position_at_s(ref)
    nodes, edges, attrs = [], [], []

    def node(xy, kind=0, t=0., v=0.):
        x, y = xy - origin
        nodes.append((x, y, 0., kind, 0., float(kind != 0), t / 10, v / 40))
        return len(nodes) - 1

    def edge(i, j, kind=0):
        dx, dy = nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]
        edges.append((i, j))
        attrs.append((np.hypot(dx, dy), kind, 1 if dy < -.1 else 2 if dy > .1 else 0))

    # A shared lane (e.g. the two circulating actors) contributes road nodes once.
    roads = {}
    for j, path in enumerate(paths):
        if path.lane_indices in roads:
            continue
        if stations:
            center = stations[j - 1][1] if j else ref
            positions = np.clip(center + np.arange(-60, 61, 10), 0., path.length_m)
        else:
            positions = np.r_[0., ref, 60., 100., 150., 200., 250., path.length_m]
        line = [node(path.position_at_s(s)) for s in np.unique(positions)]
        roads[path.lane_indices] = line
        for a, b in pairwise(line):
            edge(a, b)
    xy = np.asarray(nodes)[:, :2]
    for left, right in combinations(roads.values(), 2):
        distance = np.linalg.norm(xy[left, None] - xy[right], axis=2)
        for i, j in zip(*np.where(distance <= 4.), strict=True):
            edge(left[i], right[j])
            edge(right[j], left[i])

    times = np.arange(scenes.HORIZON * 5 + 1) / 50
    for role, path, (s, u) in zip(routes["roles"], paths, poses, strict=True):
        motion, _ = scenes.nominal(path, s, u, role, row, times)
        speeds = np.linalg.norm(np.gradient(motion[:, :2], .02, axis=0), axis=1)
        speeds[0] = u
        ticks = set(range(0, len(times), 150))
        if role == "lead_braker":
            ticks.update((25, 40, 133))
        if role == "cutin_challenger":
            ticks.update(round(50 * (.4 + row[4] * p)) for p in (0., .5, 1.))
        line = []
        for t in sorted(ticks):
            kind = 3 if role != "ego" else (1 if t == 0 else 2)
            i = node(motion[t, :2], kind, times[t], speeds[t])
            line.append(i)
            nearest = int(np.argmin(np.sum((xy - nodes[i][:2]) ** 2, axis=1)))
            edge(i, nearest)
            edge(nearest, i)
        for a, b in pairwise(line):
            edge(a, b, 1 if role == "ego" else 2)
    outgoing = [[] for _ in nodes]
    for k, (a, _) in enumerate(edges):
        outgoing[a].append(k)
    dual = [(k, j) for k, (_, b) in enumerate(edges) for j in outgoing[b]]
    return ScenarioGraph(x=torch.tensor(np.asarray(nodes), dtype=torch.float32),
                         edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
                         edge_attr=torch.tensor(np.asarray(attrs), dtype=torch.float32),
                         edge_graph_index=torch.tensor(dual, dtype=torch.long).T.contiguous(),
                         weather_attr=torch.zeros(1, 8))


def protocol(reg, history, subset):
    from testing_methods.baselines.scenario_fuzz import model, pool

    code = [Path(__file__), Path(recent.__file__), Path(rgpe.__file__), Path(model.__file__),
            Path(pool.__file__), ROOT / "experiments/low_rate/selection.py",
            ROOT / "testing_methods/baselines/scenario_fuzz/graphs.py"]
    return dict(bank=sha256_file(bank.REG), generator=reg["models_sha256"],
                history=archive_fingerprints(history), sources=list(SOURCES[subset]),
                domain=history[0].domain.to_dict(), config=asdict(CONFIG), lambda_r=.1,
                branches=list(BRANCHES[subset]), contract=joint_learning.contract(),
                graph_config=asdict(model.DEFAULT) if subset == "m6" else None,
                graph_device="cuda" if subset == "m6" else None,
                code={p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in code},
                torch=str(torch.__version__), numpy=np.__version__,
                isolation="sys.addaudithook, public registration, generator and selected historical trials only")


def validate_prior(prior, names):
    shape = (len(names), bank.SIZES["target"], 2)
    means, blocks = np.asarray(prior["means"]), np.asarray(prior["blocks"])
    if (prior["names"] != list(names) or means.shape != shape or blocks.shape != (*shape, 2)
            or not np.isfinite(means).all() or not np.isfinite(blocks).all()
            or not np.allclose(blocks, blocks.swapaxes(-1, -2), rtol=0, atol=1e-12)
            or not np.array_equal(prior["weights"], np.full(len(names), 1 / len(names)))):
        raise ValueError("Invalid prior tensors")
    smallest = float(np.linalg.eigvalsh(blocks).min())
    if not smallest >= -1e-10:
        raise ValueError(("Indefinite covariance", smallest))
    return smallest


def branch(root, name, history, cases, train):
    folder = root / name
    kernel, prior, receipt = folder / "target_kernel.pt", folder / "prior.json.gz", folder / "receipt.json"
    joint = name == "joint"
    names = [a.source_id for a in history]
    if train and not receipt.exists():
        with PeakMemory(CONFIG.device) as memory:
            start = time.perf_counter()
            base, scale = joint_learning.train_target(history, kernel, lambda_r=.1, joint=joint, config=CONFIG)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            sources = build_sources(base, history, cases, scale)
            prior_s = time.perf_counter() - start
            minimum = validate_prior(sources, names)
            freeze(prior, {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in sources.items()})
        freeze(receipt, dict(model=sha256_file(kernel), prior=sha256_file(prior), training_s=fit_s,
                             prior_s=prior_s, resources=memory.result, min_eigenvalue=minimum,
                             margin_scale=asdict(scale) if scale else None))
    info = read_json(receipt)
    if (info["model"] != sha256_file(kernel) or info["prior"] != sha256_file(prior)):
        raise ValueError(("Changed kernel or prior", folder))
    scale = MarginScale.historical(history) if joint else None
    spec = joint_learning.model_specification(history, replace(CONFIG, historical_rss=joint),
                                               joint=joint, scale=scale, lambda_r=.1)
    base, _ = joint_learning.load(kernel, expected=spec)
    sources = {k: v if k == "names" else np.asarray(v) for k, v in read_json(prior).items()}
    minimum = validate_prior(sources, names)
    if info["margin_scale"] != spec["margin_scale"] or minimum != info["min_eigenvalue"]:
        raise ValueError(("Changed prior metadata", folder))
    return base, sources, info


def recent_prior(root, arm, history, x, train):
    path = root / f"{arm}.pt"
    receipt = path.with_suffix(".json")
    fingerprints = archive_fingerprints(history)
    if train and not receipt.exists():
        with PeakMemory() as memory:
            data = recent.train(history, arm)
        tmp = path.with_suffix(".tmp")
        torch.save(data, tmp)
        tmp.replace(path)
        freeze(receipt, dict(model=sha256_file(path), history=fingerprints,
                             code=sha256_file(Path(recent.__file__)), resources=memory.result,
                             training_s=memory.result["wall_s"]))
    info = read_json(receipt)
    if (info["model"] != sha256_file(path) or info["history"] != fingerprints
            or info["code"] != sha256_file(Path(recent.__file__))):
        raise ValueError(("Changed baseline", arm))
    data = torch.load(path, map_location="cpu", weights_only=True)
    gp = recent.frozen_gp(arm, torch.from_numpy(x), data)
    if any(not torch.isfinite(t).all() for t in gp if t is not None):
        raise ValueError(("Nonfinite baseline", arm))
    return info


def load_rgpe(root):
    """Rebuild the Cholesky factors from fitted parameters, without fitting again."""
    data = read_json(root / "rgpe.json.gz")
    models = [rgpe.GaussianProcess(data["x"], d["y"], parameters=np.asarray(d["parameters"]))
              for d in data["models"]]
    return data["center"], data["scale"], models


def caches(root, history, x, base, sources, train):
    receipt = root / "cache_receipt.json"
    fitted, static = root / "rgpe.json.gz", root / "static.json.gz"
    if train and not receipt.exists():
        with PeakMemory() as memory:
            start = time.perf_counter()
            center, scale, models = rgpe.fit_history(history)
            fit_s = time.perf_counter() - start
            freeze(fitted, dict(center=center, scale=scale, x=models[0].x.tolist(),
                                models=[dict(y=m.y.tolist(), parameters=m.parameters.tolist())
                                        for m in models]))
            start = time.perf_counter()
            probabilities = static_prior(base, sources, x)
            static_s = time.perf_counter() - start
            freeze(static, dict(probabilities=probabilities.tolist()))
        freeze(receipt, dict(rgpe=sha256_file(fitted), static=sha256_file(static),
                             history=archive_fingerprints(history), training_s=fit_s,
                             static_s=static_s, resources=memory.result))
    info = read_json(receipt)
    if (info["rgpe"] != sha256_file(fitted) or info["static"] != sha256_file(static)
            or info["history"] != archive_fingerprints(history)):
        raise ValueError(("Changed fitted priors", root))
    center, scale, models = load_rgpe(root)
    margins = np.concatenate([a.continuous_margin for a in history])
    if center != float(margins.mean()) or scale != max(float(margins.std()), 1e-8):
        raise ValueError("Incorrect RGPE margin normalization")
    for archive, model in zip(history, models, strict=True):
        y = rgpe.objective(archive.collision, (archive.continuous_margin - center) / scale)
        if (not np.array_equal(model.x, archive.x) or not np.array_equal(model.y, y)
                or not np.isfinite(model.predictions(x)[0]).all()):
            raise ValueError("Invalid RGPE model")
    p = np.asarray(read_json(static)["probabilities"])
    if (p.shape != (len(x),) or not ((p >= 0) & (p <= 1)).all()
            or not np.allclose(p, static_prior(base, sources, x), rtol=0, atol=1e-12)):
        raise ValueError("Invalid static prior")
    return info


def matches_protocol(saved, current):
    return (saved == {**current, "code": saved["code"]}
            and source_contract_matches(saved["code"], current["code"]))


def graph_model(root, routes, history, cases, train):
    from testing_methods.baselines.scenario_fuzz import model, pool

    folder = root / "scenario_fuzz"
    layout, risk, receipt = folder / "routes.json.gz", folder / "risk.pt", folder / "receipt.json"
    if train:
        freeze(layout, routes)
    if read_json(layout) != routes:
        raise ValueError("Changed public routes")
    definition = dict(routes=sha256_file(layout), adapter=sha256_file(Path(__file__)),
                      roles=routes["roles"], scene=routes["scene"], nominal_hz=50,
                      inputs="Public RoutePolyline, initial placements and nominal scheduled motions")
    graph_fn = partial(naturalistic_graph, routes=routes)
    if train and not receipt.exists():
        # Each graph job owns a dedicated process. Only the device differs from the CPU default.
        model.TRAINING_DEVICE = "cuda"
        if not torch.cuda.is_available():
            raise RuntimeError("Registered graph training requires CUDA")
        with PeakMemory(model.TRAINING_DEVICE) as memory:
            tmp = risk.with_suffix(".tmp")
            model.train(history, tmp, graph_fn=graph_fn, graph_definition=definition)
            tmp.replace(risk)
        _, state = model.load(risk)
        freeze(receipt, dict(model=sha256_file(risk), routes=sha256_file(layout),
                             history=archive_fingerprints(history), config=asdict(model.DEFAULT),
                             resources=memory.result, device=torch.cuda.get_device_name(0),
                             training_s=state["training_s"], training_rows=state["training_rows"],
                             validation_rows=state["validation_rows"]))
    info = read_json(receipt)
    if (info["model"] != sha256_file(risk) or info["routes"] != sha256_file(layout)
            or info["history"] != archive_fingerprints(history) or info["config"] != asdict(model.DEFAULT)):
        raise ValueError("Changed graph inputs")
    classifier, state = model.load(risk)
    key = Path(__file__).resolve().relative_to(ROOT).as_posix()
    recorded = state["graph_definition"]
    if (state["history_fingerprints"] != info["history"]
            or recorded != {**definition, "adapter": recorded["adapter"]}
            or not source_contract_matches({key: recorded["adapter"]}, {key: definition["adapter"]})
            or state["parameter_definition"] != history[0].domain.to_dict()
            or state["config"] != info["config"] or state["training_device"] != "cuda"
            or state["history_ids"] != list(bank.HISTORY) or state["training_s"] != info["training_s"]
            or state["training_rows"] != 2880 or state["validation_rows"] != 720
            or len(state["curve"]) != model.DEFAULT.epochs
            or not np.isfinite([e["historical_validation_focal_loss"] for e in state["curve"]]).all()):
        raise ValueError("Invalid ScenarioFuzz checkpoint")
    p = pool.probabilities(classifier, cases, graph_fn=graph_fn)
    if p.shape != (len(cases),) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid public graph predictions")
    return info


def fit_or_verify(reg, scene, subset, graph, train):
    root = MODELS / scene / subset
    history = archives(reg, scene, subset)
    domain, cases = public(reg, scene, "target")
    x = domain.features(cases)
    registration = root / "registration.json"
    spec = protocol(reg, history, subset)
    if train:
        freeze(registration, spec)
    if not matches_protocol(read_json(registration), spec):
        raise ValueError(("Changed model protocol", root))
    if graph:
        return {"scenario_fuzz": graph_model(root, reg["plans"][scene]["routes"], history, cases, train)}
    records = {}
    for name in BRANCHES[subset]:
        base, sources, records[name] = branch(root, name, history, cases, train)
        if name == "joint":
            records["cache"] = caches(root, history, x, base, sources, train)
        print(scene, subset, name, records[name]["training_s"], flush=True)
    for arm in ARMS:
        records[arm] = recent_prior(root, arm, history, x, train)
        print(scene, subset, arm, records[arm]["training_s"], flush=True)
    return records


def training_inputs(scene, subset):
    return PUBLIC | history_inputs(scene, subset)


def audited_fit(scene, job):
    graph = job == "graph"
    subset = "m6" if graph else job
    root = MODELS / scene / subset
    allowed, reads = training_inputs(scene, subset), set()
    sys.addaudithook(partial(historical_io, allowed=allowed, output=root, reads=reads))
    initialize_worker()
    receipt = root / ("scenario_fuzz" if graph else "") / "run.json"
    started = time.time()
    start = time.perf_counter()
    records = fit_or_verify(read_json(bank.REG), scene, subset, graph, True)
    if reads != allowed:
        raise PermissionError(("Unexpected training input set", reads ^ allowed))
    if not receipt.exists():
        freeze(receipt, dict(scene=scene, subset=subset, job=job, pid=os.getpid(),
                             executable=sys.executable, audit="sys.addaudithook",
                             reads=sorted(p.relative_to(ROOT).as_posix() for p in reads),
                             registration=sha256_file(root / "registration.json"),
                             started=started, ended=time.time(), wall_s=time.perf_counter() - start,
                             training_s=sum(r["training_s"] for r in records.values())))
    print("Verified", scene, job, read_json(receipt)["wall_s"], flush=True)


def verify():
    sys.addaudithook(historical_io)
    initialize_worker()
    reg = read_json(bank.REG)
    result = {}
    for scene in gmm.SCENES:
        result[scene] = {}
        for subset in SOURCES:
            root = MODELS / scene / subset
            records = fit_or_verify(reg, scene, subset, False, False)
            runs = [read_json(root / "run.json")]
            if subset == "m6":
                records.update(fit_or_verify(reg, scene, subset, True, False))
                runs.append(read_json(root / "scenario_fuzz/run.json"))
            for run in runs:
                if (run["registration"] != sha256_file(root / "registration.json")
                        or run["audit"] != "sys.addaudithook" or run["subset"] != subset
                        or run["scene"] != scene
                        or {ROOT / p for p in run["reads"]} != training_inputs(scene, subset)):
                    raise ValueError(("Unverified training process", root))
            result[scene][subset] = dict(runs=runs, models=records)
    runs = [r for scene in result.values() for cfg in scene.values() for r in cfg["runs"]]
    return freeze(SUMMARY, dict(bank=sha256_file(bank.REG), scenes=result,
                                span_s=max(r["ended"] for r in runs) - min(r["started"] for r in runs),
                                training_s=sum(r["training_s"] for r in runs), new_physical_calls=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=(*SOURCES, "graph", "verify"))
    parser.add_argument("scene", choices=gmm.SCENES, nargs="?")
    args = parser.parse_args()
    if args.job == "verify":
        verify()
    elif not args.scene:
        parser.error("A training job needs a scene")
    else:
        audited_fit(args.scene, args.job)
