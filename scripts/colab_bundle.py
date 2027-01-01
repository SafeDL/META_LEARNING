"""Reproducible source snapshot, input manifests and lossless tar volumes. Python >= 3.10."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import stat
import subprocess
import tarfile
import tempfile

VOLUME_FORMAT = "tar-uncompressed-deterministic-v1"
CODE = "rmt-win-code"
HISTORY = "rmt-win-base-history"
TARGETS = "rmt-win-base-targets"
M = "results/manifold_transfer/"
LOW = "results/low_rate/"
JOINT = "results/lifelong_transfer/joint_likelihood/"
K = "results/k_shot_adaptation/"
BANKS = [LOW + "pilot/ramp_arrival_strata/"] + [
    LOW + "confirmation/banks/two_vehicle_" + scene + "/"
    for scene in ("unsignalized_intersection", "unprotected_left_turn", "t_junction_merge")]
SIM_ENV = "rmt-win-sim-env"
SIM_SRC = "sim_src/metadrive/"
AGENTS = "cache/metadrive_agents/"
AGENT_DIRS = ("AIM", "decisionforce_CoPO", "OSRL", "osrl_weights", "TS2C", "weight_audit")
EXPERT = AGENTS + "metadrive/metadrive/examples/ppo_expert/expert_weights.npz"
SIM_PRUNE = {".git", ".idea", "__pycache__"}
SIM_BAD_EXT = (".pyc", ".pyd", ".dll", ".exe")
SIM_BAD_AGENT_PARTS = {"runtime", "physics_runtime"}
SIM_SENSITIVE = re.compile(r"secret|credential|rclone\.conf|\.rclone\.conf|(^|/)\.env$|id_rsa|\.pem$|(^|/)pat[./_]", re.I)
SIM_CONTENT = re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[\w]{40,}|GOCSPX-[\w-]{16,}|(?<![A-Za-z0-9+/])1//[\w-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
SIM_TEXT_EXT = (".py", ".json", ".yaml", ".yml", ".md", ".txt", ".cfg", ".toml", ".ini", ".sh", ".ipynb", ".rst", ".in")
SOURCES = "testing_methods experiments driving_envs controllers scripts tests".split()
LIMIT = 10 * 1024**2
BLOCKED = {"__pycache__", "cache", "manuscript", "docs", "figures", "rclone.conf"}
HISTORY_FILES = {M + name for name in (
    "antihijack.json.gz", "contest.json.gz", "upgrade_contest.json.gz",
    "calibration_frozen.json", "calibration_frozen.sha256"
)} | {JOINT + "calibration_protocol.json"}
HISTORY_DIRS = [M + "history/", M + "baselines/", M + "mismatch/models/",
                K + "data/history/", K + "physical/history/", JOINT + "models/"]
HIST_RULES = [
    r"results/k_shot_adaptation/data/history/[\w-]+/(manifest\.json|history_\w+\.npz)",
    r"results/k_shot_adaptation/physical/history/[\w-]+/history_\w+/(manifest\.json|calls\.jsonl|attempt_costs\.jsonl\.gz|executions/\d{6}\.json\.gz)",
    JOINT + r"models/\w+/(joint|collision_only)/(historical_encoder|target_kernel)\.pt",
    M + r"baselines/(atslg|hyperbo)/\w+\.(json|pt)",
    M + r"history/((protocol|training)\.json|paired\.json\.gz|\w+/\w+/[01]/(training\.json|target_kernel\.pt|(?:11|23|37|53|71)/(antihijack|contest|joint|route_screen_[048])\.json\.gz))",
    M + r"mismatch/models/(batch\.json|\w+/\w+/((specification|receipt)\.json|(atslg|hyperbo|target_kernel)\.pt))",
]
BANK_RULE = re.compile(
    r"registration\.json|history/((verification|resources|run_\d+)\.json|trials\.json\.gz|"
    r"native/(copo_inter|md_ppo_expert|md_sac_hist|target_linear_mpc)/\d{4}\.json\.gz)|"
    r"models/(registration\.json|safety\.json\.gz|(collision|joint)/(prior\.json\.gz|receipt\.json|target_kernel\.pt)|"
    r"scenario_fuzz/(receipt\.json|registration\.json|risk\.pt|routes\.json\.gz))")


def safe(name):
    parts = name.lower().split("/")
    return (not re.search(r'[\\:*?"<>|\x00-\x1f]', name)
            and not any(p in BLOCKED or p.startswith(".") or not p or p.endswith((" ", ".", ".rclone.conf"))
                        for p in parts)
            and not re.search(r"secret|token|credential|(^|/)pat[./_]", name, re.I))


EXTRA_SOURCE_FILES = {
    "controllers/metadrive/sources.json",
    "controllers/metadrive/osrl_candidates.json",
}


def source(name):
    return safe(name) and (name == "pyproject.toml" or name in EXTRA_SOURCE_FILES or (
        name.split("/")[0] in SOURCES and not {"results", "natural_dataset"}.intersection(name.lower().split("/"))
        and name.endswith((".py", ".pyi", ".ps1", ".sh", ".ipynb"))))


def assert_history_only(rel_path):
    name = str(rel_path).replace("\\", "/")
    if (not safe(name) or re.search(r"(^|/)(target(s)?|measurements|paid|natural_dataset|evaluation)(/|$)", name, re.I)
            or not (name in HISTORY_FILES or any(re.fullmatch(r, name) for r in HIST_RULES)
                    or any(name.startswith(b) and BANK_RULE.fullmatch(name[len(b):]) for b in BANKS))):
        raise ValueError(f"Unapproved history input: {name}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf8", newline="\n")


def regular(path):
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Link disallowed: {path}")
    return info


def walk(root, prefix):
    folder = root / prefix
    regular(folder)
    for item in os.scandir(folder):
        name = prefix + item.name
        if not safe(name):
            continue
        if item.is_dir(follow_symlinks=False):
            yield from walk(root, name + "/")
        elif item.is_file(follow_symlinks=False):
            yield name


def outdir(root, name):
    folder = root / "cache/colab_bundle" / name
    if folder.resolve() != folder:
        raise ValueError("Unsafe output directory")
    folder.mkdir(parents=True, exist_ok=True)
    allowed = {"code_bundle.tar.gz", "code_manifest.json"} if name == CODE else {"files_from.txt", "inputs_sha256.json"}
    for p in folder.iterdir():
        if name != CODE and p.name == "volumes" and stat.S_ISDIR(regular(p).st_mode):
            continue
        if p.name not in allowed or regular(p).st_nlink != 1:
            raise ValueError("Unexpected cache entry")
    return folder


def build_code(root):
    names = [name for d in SOURCES if (root/d).is_dir() for name in walk(root, d + "/") if source(name)]
    if (root/"pyproject.toml").is_file():
        names.append("pyproject.toml")
    if not names or not all(map(source, names)):
        raise ValueError("Invalid source list")
    folder = outdir(root, CODE)
    dest = folder / "code_bundle.tar.gz"
    files, sizes = {}, {}
    with dest.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as archive:
        for name in sorted(names):
            regular(root/name)
            data = (root/name).read_bytes()
            if re.search(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[\w]{40,}|GOCSPX-[\w-]{16,}|1//[\w-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)", data):
                raise ValueError("Sensitive source content")
            info = tarfile.TarInfo(name)
            info.size = sizes[name] = len(data)
            archive.addfile(info, io.BytesIO(data))
            files[name] = hashlib.sha256(data).hexdigest()
    size = dest.stat().st_size
    if size >= LIMIT:
        raise ValueError("Bundle exceeds size limit")
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root,
                          capture_output=True, text=True).stdout.strip() if (root/".git").exists() else None
    result = dict(files=files, sizes=sizes, file_count=len(files), git_head=head,
                  bundle_bytes=size, bundle_sha256=sha256_file(dest))
    write(folder/"code_manifest.json", result)
    return result


def history_paths(root):
    names = set(HISTORY_FILES)
    for prefix in HISTORY_DIRS:
        names.update(walk(root, prefix))
    for b in BANKS:
        names.add(b+"registration.json")
        for sub in ("history/", "models/"):
            names.update(walk(root, b+sub))
        if b != BANKS[0]:
            if read(root/b/"models/safety.json.gz")["history"] != sha256_file(root/b/"history/trials.json.gz"):
                raise ValueError("History safety provenance mismatch")
    for name in sorted(names):
        assert_history_only(name)
    return names


def sealed_name(raw):
    name = str(raw).replace("\\", "/")
    if ".." in name.split("/"):
        raise ValueError("Parent reference")
    if re.match(r"^[A-Za-z]:/", name):
        match = re.fullmatch(r"[A-Za-z]:/(?:[^/:]+/)*META_LEARNING/(results/.+|natural_dataset/.+)", name, re.I)
        if not match:
            raise ValueError("Foreign absolute path")
        name = match[1]
    if not safe(name):
        raise ValueError("Invalid sealed path")
    return name


def target_paths(root, history):
    # RQ2 needs both platforms' versioned banks, policies and fixed-suite receipts.
    folders = [K+"physical/target/", K+"candidates/", LOW, JOINT, "results/lifelong_transfer/policy_regression/",
               "results/policy_regression/", "results/dqn_continual_learning/", "results/public_ads/",
               "results/unified_ablation/"]
    folders += [M+d+"/" for d in ("measurements", "mechanism_calibration", "platform_b_expansion",
                                   "naturalistic_gmm", "paid", "metadrive_regression", "naturalistic",
                                   "standard_benchmark", "symmetric_benchmark", "replay/regression_a", "replay/regression_b")]
    names = {n for folder in folders for n in walk(root, folder)
             if n.endswith((".json", ".jsonl", ".gz", ".npz", ".sha256", ".pt", ".zip", ".csv"))}
    names.update(M+p.name for p in (root/M).iterdir() if p.name.endswith((".json", ".json.gz")))
    registry = read(root/M/"inputs.json.gz")
    expected, audit = {}, {}
    for key in ("files", "banks"):
        missing = {}
        for raw, digest in registry[key].items():
            n = sealed_name(raw)
            if not n.startswith("results/"):
                raise ValueError("Unexpected registration")
            if key == "files" and (root/n).is_file():
                names.add(n)
                expected[n] = digest
            elif key == "banks" and (root/n/"manifest.json").is_file():
                names.update(walk(root, n+"/"))
            else:
                missing[n] = digest
        audit[key] = dict(registered=len(registry[key]), missing=missing)
    gmm = read(root/M/"naturalistic_gmm/gmm_models.json.gz")["inputs"]
    for raw, digest in gmm.items():
        n = sealed_name(raw).replace(M+"p2_standard_benchmark/", M+"standard_benchmark/")
        if not (n.startswith(M+"standard_benchmark/natural/") or
                re.fullmatch(r"natural_dataset/(highD/prepared/(scenario_conditions/dataset\.npz|sequence_cache/(agent_states|agent_valid|sequence_id|split_index)\.npy)|(inD|exiD|rounD)/data/\d\d_(tracks|tracksMeta|recordingMeta)\.csv)", n)):
            raise ValueError("Unexpected GMM dependency")
        names.add(n)
        expected[n] = digest
    if len(gmm) != 457:
        raise ValueError("Incomplete GMM provenance")
    return names - history, expected, audit


def check_name(name, kind):
    if kind == HISTORY:
        assert_history_only(name)
    elif kind == TARGETS:
        if not safe(name) or not name.startswith(("results/", "natural_dataset/")):
            raise ValueError("Invalid target path")
    elif kind != CODE or not source(name):
        raise ValueError("Invalid code path")


def inspect_files(root, names, kind, expected=None):
    parents = set()

    def inspect(name):
        check_name(name, kind)
        path = root/name
        if path.parent not in parents:
            if not path.parent.resolve().is_relative_to(root):
                raise ValueError("Escaped root")
            parents.add(path.parent)
        info = regular(path)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(name)
        data = dict(size=info.st_size, sha256=sha256_file(path))
        if expected is not None and data != expected[name]:
            raise ValueError(f"Size or SHA-256 mismatch: {name}")
        return name, data

    files = {}
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(names), 4096):
            files.update(pool.map(inspect, names[i:i+4096]))
            if i % 40960 == 0:
                print(f"{kind}: {len(files)}/{len(names)}", flush=True)
    return files


def build_base(root, kind):
    names = history_paths(root)
    audit = {}
    if kind == TARGETS:
        history = read(root/"cache/colab_bundle"/HISTORY/"inputs_sha256.json")["files"] if (
            root/"cache/colab_bundle"/HISTORY/"inputs_sha256.json").exists() else {}
        names, expected, audit = target_paths(root, names)
        for n in expected.keys() - names:
            if sha256_file(root/n) != expected[n] or (history and history[n]["sha256"] != expected[n]):
                raise ValueError(n)
    files = inspect_files(root, sorted(names), kind)
    if kind == TARGETS:
        for n in expected.keys() & names:
            if files[n]["sha256"] != expected[n]:
                raise ValueError(f"Registration mismatch: {n}")
        for raw, digest in read(root/M/"inputs.json.gz")["banks"].items():
            bank = sealed_name(raw)
            if bank in audit["banks"]["missing"]:
                continue
            spec = read(root/bank/"manifest.json")
            h = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
            paths = spec.get("execution_refs")
            for i in range(len(spec["scenarios"])):
                key = sealed_name(paths[i]) if paths else f"{bank}/executions/{i:06d}.json.gz"
                h.update(bytes.fromhex(files[key]["sha256"]))
            if h.hexdigest() != digest:
                raise ValueError(f"Bank mismatch: {bank}")
    folder = outdir(root, kind)
    result = dict(base_name=kind, file_count=len(files), total_bytes=sum(v["size"] for v in files.values()),
                  files=files, registration=audit)
    (folder/"files_from.txt").write_text("".join(n+"\n" for n in files), encoding="utf8", newline="\n")
    write(folder/"inputs_sha256.json", result)
    return result


def read_inputs(path, kind):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate manifest key")
        return obj

    with path.open(encoding="utf8") as stream:
        data = json.load(stream, object_pairs_hook=unique)
    files = data["files"]
    if (kind not in (HISTORY, TARGETS) or data["base_name"] != kind or not files
            or len(files) != data["file_count"]
            or sum(v["size"] for v in files.values()) != data["total_bytes"]):
        raise ValueError("Invalid base or totals")
    for name, meta in files.items():
        check_name(name, kind)
        if ("\\" in name or type(meta["size"]) != int or meta["size"] < 0
                or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])):
            raise ValueError("Invalid POSIX input, size or SHA-256")
    return data


def volume_group(name):
    if name.startswith((SIM_SRC, AGENTS)):
        return "sim_env"
    return "natural_dataset" if name.startswith("natural_dataset/") else "results"


def volume_plan(files, limits):
    # Include PAX long paths, member padding, two EOF blocks and record padding.
    block, record = tarfile.BLOCKSIZE, tarfile.RECORDSIZE
    batch, used, group = [], 0, None
    for name in sorted(files):
        current = volume_group(name)
        info = tarfile.TarInfo(name)
        info.size = files[name]["size"]
        size = len(info.tobuf(tarfile.PAX_FORMAT)) + (info.size + block-1)//block*block
        final = (used + size + 2*block + record-1)//record*record
        if batch and (current != group or final > limits[current]):
            yield group, batch
            batch, used = [], 0
        group = current
        batch.append(name)
        used += size
    if batch:
        yield group, batch


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.sha.update(data)
        return data


def write_volume(root, path, names, files, locate=None):
    parents = set()
    with tarfile.open(path, "w:", format=tarfile.PAX_FORMAT, copybufsize=1024**2) as archive:
        for name in names:
            src = locate(name) if locate else root/name
            if src.parent not in parents:
                if src.parent.resolve(strict=True) != src.parent:
                    raise ValueError("Linked input directory")
                parents.add(src.parent)
            st = regular(src)
            if not stat.S_ISREG(st.st_mode) or st.st_size != files[name]["size"]:
                raise ValueError(f"Invalid input or size: {name}")
            info = tarfile.TarInfo(name)
            info.size, info.mode = st.st_size, stat.S_IMODE(st.st_mode)
            info.mtime = info.uid = info.gid = 0
            info.uname = info.gname = ""
            with src.open("rb") as stream:
                reader = HashReader(stream)
                archive.addfile(info, reader)
                if stream.read(1) or reader.sha.hexdigest() != files[name]["sha256"]:
                    raise ValueError(f"Input SHA-256 mismatch: {name}")


def pack_volumes(root, base, bundle_dir="cache/colab_bundle",
                 max_results_volume_mb=1024, max_natural_volume_mb=2048):
    root = Path(root).resolve()
    kind = {"history": HISTORY, "targets": TARGETS}[base]
    limits = {"results": max_results_volume_mb*2**20, "natural_dataset": max_natural_volume_mb*2**20}
    if min(limits.values()) <= 0:
        raise ValueError("Positive volume limits required")
    folder = Path(os.path.abspath(root/bundle_dir/kind))
    manifest = folder/"inputs_sha256.json"
    dest = folder/"volumes"
    if manifest.resolve() != manifest or dest.resolve() != dest:
        raise ValueError("Linked bundle path")
    digest = sha256_file(manifest)
    inputs = read_inputs(manifest, kind)
    files = inputs["files"]
    dest.mkdir(exist_ok=True)
    volumes, seen = [], set()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for i, (group, names) in enumerate(volume_plan(files, limits)):
            name = f"part_{i:03d}.tar"
            path = Path(tmp)/name
            write_volume(root, path, names, files)
            size = path.stat().st_size
            if size > limits[group] and len(names) != 1:
                raise ValueError("Exceeded volume limit")
            entry = dict(name=name, group=group, bytes=size, sha256=sha256_file(path), file_count=len(names))
            final = dest/name
            if final.exists():
                regular(final)
                if sha256_file(final) != entry["sha256"]:
                    raise ValueError(f"Refusing to replace a different volume: {name}")
            else:
                path.replace(final)
            volumes.append(entry)
            seen.update(names)
            print(kind, name, size, len(seen), flush=True)
        if (seen != files.keys() or sum(v["file_count"] for v in volumes) != len(files)
                or sha256_file(manifest) != digest):
            raise ValueError("Incomplete or changed base")
        result = dict(base_name=kind, inputs_manifest_sha256=digest, format=VOLUME_FORMAT,
                      volume_count=len(volumes), total_files=len(files), total_bytes=inputs["total_bytes"],
                      total_archive_bytes=sum(v["bytes"] for v in volumes), volumes=volumes)
        index = Path(tmp)/"volume_manifest.json"
        write(index, result)
        index.replace(dest/index.name)
    return result


def check_sim_name(name):
    """Hard whitelist for the sim-env bundle. Raises ValueError on any unapproved path."""
    name = str(name)
    parts = name.split("/")
    if (not name or "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name)
            or re.search(r'[:*?"<>|\x00-\x1f]', name) or any(p in ("", ".", "..") for p in parts)
            or any(p.endswith((" ", ".")) for p in parts)):
        raise ValueError(f"Invalid sim-env path: {name}")
    if name.startswith(SIM_SRC):
        pass
    elif name == EXPERT or (name.startswith(AGENTS) and parts[2:3] and parts[2] in AGENT_DIRS and len(parts) > 3):
        if {p.lower() for p in parts} & SIM_BAD_AGENT_PARTS:
            raise ValueError(f"Blocked runtime directory: {name}")
    else:
        raise ValueError(f"Unapproved sim-env path: {name}")
    if {p.lower() for p in parts} & {p.lower() for p in SIM_PRUNE} or name.lower().endswith(SIM_BAD_EXT):
        raise ValueError(f"Blocked binary or VCS path: {name}")
    if SIM_SENSITIVE.search(name):
        raise ValueError(f"Sensitive sim-env path: {name}")
    return name


def sim_walk(folder, prefix):
    """Yield (archive_name, path) below folder, pruning VCS/cache dirs and Windows binaries."""
    regular(folder)
    for item in sorted(os.scandir(folder), key=lambda e: e.name):
        if item.name in SIM_PRUNE or item.name.endswith(".egg-info") and item.is_dir(follow_symlinks=False):
            continue
        name = prefix + item.name
        if item.is_dir(follow_symlinks=False):
            yield from sim_walk(Path(item.path), name + "/")
        elif item.is_file(follow_symlinks=False):
            if not item.name.lower().endswith(SIM_BAD_EXT):
                yield name, Path(item.path)
        else:
            raise ValueError(f"Link or special file disallowed: {item.path}")


def sim_registered(root):
    """Registered checkpoint/config paths from controllers/metadrive/sources.json (existing ones only)."""
    catalog = json.loads((root/"controllers/metadrive/sources.json").read_text(encoding="utf8"))
    found, missing = {}, {}
    for pid, rec in (catalog["profiles"] | catalog["candidates"]).items():
        for role in ("checkpoint", "config"):
            art = rec.get(role)
            if art:
                (found if (root/AGENTS/art["path"]).is_file() else missing)[f"{pid}:{role}"] = art
    return found, missing


def sim_collect(root, metadrive_src):
    root, src = Path(root).resolve(), Path(metadrive_src).resolve()
    if not (src/"metadrive/version.py").is_file():
        raise ValueError("metadrive source tree not found")
    locate = {}
    for name, path in sim_walk(src, SIM_SRC):
        locate[name] = path
    base = root/AGENTS
    for d in AGENT_DIRS:
        if (base/d).is_dir():
            for name, path in sim_walk(base/d, AGENTS + d + "/"):
                locate[name] = path
    if (root/EXPERT).is_file():
        locate[EXPERT] = root/EXPERT
    found, missing = sim_registered(root)
    for key, art in found.items():
        name = AGENTS + art["path"]
        check_sim_name(name)  # a registered weight outside the whitelist is a hard conflict
        locate[name] = root/name
    for name in locate:
        check_sim_name(name)
    return locate, found, missing


def build_sim_env(root, metadrive_src=Path(r"F:\PyCharm 2024.3.2\work\metadrive")):
    root = Path(root).resolve()
    locate, found, missing = sim_collect(root, metadrive_src)
    files, scanned = {}, 0

    def inspect(name):
        path = locate[name]
        info = regular(path)
        digest, h = hashlib.sha256(), None
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
                if h is None and len(block) and name.lower().endswith(SIM_TEXT_EXT) and info.st_size <= 8*1024**2 \
                        and SIM_CONTENT.search(block):
                    raise ValueError(f"Sensitive content: {name}")
        return name, dict(size=info.st_size, sha256=digest.hexdigest())

    with ThreadPoolExecutor(8) as pool:
        files.update(pool.map(inspect, sorted(locate)))
    for key, art in found.items():
        got = files[AGENTS + art["path"]]["sha256"]
        if got != art["sha256"]:
            raise ValueError(f"Registered weight digest mismatch: {key}")
    src = Path(metadrive_src).resolve()
    git = lambda *a: subprocess.run(["git", *a], cwd=src, capture_output=True, text=True).stdout.strip()
    version = re.search(r'VERSION\s*=\s*"([^"]+)"', (src/"metadrive/version.py").read_text(encoding="utf8"))
    sources = dict(metadrive=dict(dirname=src.name, version=version and version[1], git_head=git("rev-parse", "HEAD") or None,
                                  dirty_files=len(git("status", "--porcelain").splitlines()) if (src/".git").exists() else None))
    folder = outdir(root, SIM_ENV)
    result = dict(base_name=SIM_ENV, file_count=len(files), total_bytes=sum(v["size"] for v in files.values()),
                  files=files, sources=sources,
                  registered_weights=dict(present=sorted(found), missing=sorted(missing)))
    (folder/"files_from.txt").write_text("".join(n+"\n" for n in files), encoding="utf8", newline="\n")
    write(folder/"inputs_sha256.json", result)
    return result


def read_sim_inputs(path):
    with Path(path).open(encoding="utf8") as stream:
        data = json.load(stream)
    files = data["files"]
    if (data["base_name"] != SIM_ENV or not files or len(files) != data["file_count"]
            or sum(v["size"] for v in files.values()) != data["total_bytes"]):
        raise ValueError("Invalid sim-env base or totals")
    for name, meta in files.items():
        check_sim_name(name)
        if type(meta["size"]) != int or meta["size"] < 0 or not re.fullmatch("[0-9a-f]{64}", meta["sha256"]):
            raise ValueError("Invalid sim-env size or SHA-256")
    return data


def pack_sim_env(root, metadrive_src=Path(r"F:\PyCharm 2024.3.2\work\metadrive"), bundle_dir="cache/colab_bundle",
                 max_volume_mb=1024):
    root, src = Path(root).resolve(), Path(metadrive_src).resolve()
    if max_volume_mb <= 0:
        raise ValueError("Positive volume limit required")
    folder = Path(os.path.abspath(root/bundle_dir/SIM_ENV))
    manifest, dest = folder/"inputs_sha256.json", folder/"volumes"
    if manifest.resolve() != manifest or dest.resolve() != dest:
        raise ValueError("Linked bundle path")
    digest = sha256_file(manifest)
    inputs = read_sim_inputs(manifest)
    files = inputs["files"]
    limits = {"sim_env": max_volume_mb*2**20}

    def locate(name):
        return src/name[len(SIM_SRC):] if name.startswith(SIM_SRC) else root/name

    dest.mkdir(exist_ok=True)
    volumes, seen = [], set()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for i, (group, names) in enumerate(volume_plan(files, limits)):
            name = f"part_{i:03d}.tar"
            path = Path(tmp)/name
            write_volume(root, path, names, files, locate)
            size = path.stat().st_size
            if size > limits[group] and len(names) != 1:
                raise ValueError("Exceeded volume limit")
            entry = dict(name=name, group=group, bytes=size, sha256=sha256_file(path), file_count=len(names))
            final = dest/name
            if final.exists():
                regular(final)
                if sha256_file(final) != entry["sha256"]:
                    raise ValueError(f"Refusing to replace a different volume: {name}")
            else:
                path.replace(final)
            volumes.append(entry)
            seen.update(names)
            print(SIM_ENV, name, size, len(seen), flush=True)
        if seen != files.keys() or sha256_file(manifest) != digest:
            raise ValueError("Incomplete or changed sim-env base")
        result = dict(base_name=SIM_ENV, inputs_manifest_sha256=digest, format=VOLUME_FORMAT,
                      volume_count=len(volumes), total_files=len(files), total_bytes=inputs["total_bytes"],
                      total_archive_bytes=sum(v["bytes"] for v in volumes), volumes=volumes)
        index = Path(tmp)/"volume_manifest.json"
        write(index, result)
        index.replace(dest/index.name)
    return result

def verify_manifest(manifest, root, sample=None):
    data = read(Path(manifest))
    kind = data.get("base_name", CODE)
    files = data["files"]
    if kind == CODE:
        files = {n: dict(size=data["sizes"][n], sha256=h) for n, h in files.items()}
    if not files or len(files) != data["file_count"] or (kind != CODE and
            sum(v["size"] for v in files.values()) != data["total_bytes"]):
        raise ValueError("Manifest totals mismatch")
    names = sorted(files)
    if sample is not None:
        if sample <= 0:
            raise ValueError("Positive sample required")
        names = random.Random(42).sample(names, min(len(names), sample))
    inspect_files(Path(root).resolve(), names, kind, files)
    return dict(verified=len(names), file_count=len(files))


def summary(data):
    return {k: v for k, v in data.items() if k not in ("files", "sizes", "registration")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build-code", "build-base-history", "build-base-targets",
                                           "pack-volumes", "verify-manifest", "list-summary",
                                           "build-sim-env", "pack-sim-env"])
    parser.add_argument("--metadrive-src", type=Path, default=Path(r"F:\PyCharm 2024.3.2\work\metadrive"))
    parser.add_argument("--max-sim-volume-mb", type=int, default=1024)
    parser.add_argument("--root", "--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base", choices=["history", "targets"])
    parser.add_argument("--bundle-dir", type=Path, default=Path("cache/colab_bundle"))
    parser.add_argument("--max-results-volume-mb", type=int, default=1024)
    parser.add_argument("--max-natural-volume-mb", type=int, default=2048)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sample", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "build-sim-env":
        print(summary(build_sim_env(root, args.metadrive_src)))
    elif args.action == "pack-sim-env":
        print(pack_sim_env(root, args.metadrive_src, args.bundle_dir, args.max_sim_volume_mb))
    elif args.action == "pack-volumes":
        if not args.base:
            parser.error("--base required")
        print(pack_volumes(root, args.base, args.bundle_dir, args.max_results_volume_mb,
                           args.max_natural_volume_mb))
    elif args.action == "verify-manifest":
        if not args.manifest:
            parser.error("--manifest required")
        print(verify_manifest(args.manifest, root, args.sample))
    elif args.action == "list-summary":
        for path in sorted((root/"cache/colab_bundle").glob("rmt-win-*/*.json")):
            print(path.parent.name, summary(read(path)))
    else:
        print(summary(build_code(root) if args.action == "build-code" else
                      build_base(root, HISTORY if args.action == "build-base-history" else TARGETS)))
