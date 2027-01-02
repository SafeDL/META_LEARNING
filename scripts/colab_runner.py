"""Run trusted Python shards on local SSD. See colab_launcher.ipynb for the output contract."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zlib

if __package__:
    from . import colab_bundle as bundle
else:
    import colab_bundle as bundle

DEFAULT_DRIVE = "/content/drive/MyDrive/meta-learning-av-testing"
HASH = re.compile("[0-9a-f]{64}")
CROSS_HARDWARE_RTOL = 1e-4
CROSS_HARDWARE_ATOL = 1e-4


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate_isolation(drive_root, exp_name):
    path = Path(drive_root)
    require("av-causal-risk" not in (str(path)+str(path.resolve())+exp_name).lower()
            and ".." not in path.parts and ".." not in exp_name
            and re.fullmatch(r"rmt-win-[A-Za-z0-9][A-Za-z0-9_.-]*", exp_name), "Invalid Drive destination")
    if path.resolve().is_relative_to(Path("/content/drive").resolve()):
        require(path.resolve() == Path(DEFAULT_DRIVE).resolve(), "Wrong project root")


def inside(root, name):
    require(bundle.safe(name), "Invalid relative path")
    base = Path(root).resolve()
    path = (base/name).resolve()
    require(path.is_relative_to(base) and path == base/name, "Path escaped or linked")
    return path


def resolve_sealed_path(raw_path, repo_root):
    root = Path(repo_root).resolve()
    name = str(raw_path).replace("\\", "/")
    require(".." not in name.split("/"), "Traversal")
    if Path(name).is_absolute() and Path(name).is_relative_to(root):
        name = Path(name).relative_to(root).as_posix()
    return inside(root, bundle.sealed_name(name))


def load_inputs_mapping(repo_root):
    data = bundle.read(inside(repo_root, bundle.M+"inputs.json.gz"))
    for k in ("banks", "files"):
        mapped = {resolve_sealed_path(raw, repo_root): digest for raw, digest in data[k].items()}
        require(len(mapped) == len(data[k]), "Aliased inputs")
        data[k] = mapped
    return data


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def stage_code(source, work):
    folder = Path(work)/"snapshot"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("code_manifest.json", "code_bundle.tar.gz"):
        if (source/name).resolve() != (folder/name).resolve():
            shutil.copyfile(source/name, folder/name)
    manifest = folder/"code_manifest.json"
    spec = bundle.read(manifest)
    archive = folder/"code_bundle.tar.gz"
    require(archive.stat().st_size == spec["bundle_bytes"] < bundle.LIMIT
            and bundle.sha256_file(archive) == spec["bundle_sha256"], "Code archive mismatch")
    repo = Path(tempfile.mkdtemp(prefix="repo-", dir=work))
    seen = set()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            name = member.name
            require(member.isfile() and bundle.source(name) and name not in seen
                    and name in spec["files"] and member.size == spec["sizes"][name], "Invalid archive member")
            seen.add(name)
            dest = inside(repo, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
    require(seen == set(spec["files"]), "Incomplete archive")
    bundle.verify_manifest(manifest, repo)
    return repo, spec["bundle_sha256"]


def safe_extract_tar(tar_path, dest_root, *, files=None, group=None):
    """Only create new regular files. Never follow archive links or overwrite existing data."""
    seen = set()
    with tarfile.open(tar_path, "r:") as archive:
        for member in archive:
            name = member.name
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.issparse()
                    and member.size >= 0 and name not in seen, "Invalid tar member")
            dest = inside(dest_root, name)
            if files is not None:
                require(name in files and member.size == files[name]["size"]
                        and bundle.volume_group(name) == group, "Unexpected tar input")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out, 1024**2)
                require(out.tell() == member.size, "Short tar member")
            dest.chmod(member.mode & 0o777)
            seen.add(name)
    return seen


def stage_volumes(src, repo, work, data, digest, index):
    volumes = index["volumes"]
    require(index["format"] == bundle.VOLUME_FORMAT and index["base_name"] == data["base_name"]
            and index["inputs_manifest_sha256"] == digest, "Volume manifest mismatch")
    require(index["volume_count"] == len(volumes)
            and index["total_files"] == data["file_count"] == sum(v["file_count"] for v in volumes)
            and index["total_bytes"] == data["total_bytes"]
            and index["total_archive_bytes"] == sum(v["bytes"] for v in volumes), "Invalid volume totals")
    temp = inside(work, "_stage")
    temp.mkdir(exist_ok=True)
    seen = set()
    for i, v in enumerate(volumes):
        name = f"part_{i:03d}.tar"
        require(name == v["name"] and v["file_count"] > 0, "Invalid volume sequence")
        print("[STAGE]", data["base_name"], name, flush=True)
        with tempfile.NamedTemporaryFile(dir=temp, suffix=".tar", delete=False) as out:
            path = Path(out.name)
        try:
            shutil.copyfile(inside(src, "volumes/"+name), path)
            require(path.stat().st_size == v["bytes"] and bundle.sha256_file(path) == v["sha256"],
                    f"Volume size or SHA-256 mismatch: {name}")
            entries = safe_extract_tar(path, repo, files=data["files"], group=v["group"])
            require(len(entries) == v["file_count"] and seen.isdisjoint(entries), "Volume coverage mismatch")
            seen.update(entries)
        finally:
            path.unlink(missing_ok=True)
    require(seen == data["files"].keys(), "Incomplete volume set")


def stage_loose(src, repo, data):
    def copy(name):
        dest = inside(repo, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Resolve each remote directory once. Never stat the entire FUSE
        # ancestry for every individual execution record.
        parent, leaf = name.rsplit("/", 1)
        if parent not in directories:
            directories[parent] = inside(src, parent)
        sealed = directories[parent]/leaf
        require(not sealed.is_symlink(), "Linked base input")
        with sealed.open("rb") as f, dest.open("xb") as out:
            shutil.copyfileobj(f, out, 1024**2)
        dest.chmod(0o444)

    directories = {}
    names = list(data["files"])
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(names), 2048):
            list(pool.map(copy, names[i:i+2048]))


def stage_base(src, repo, work, kind):
    require(kind in (bundle.HISTORY, bundle.TARGETS), "Unknown base")
    manifest = inside(repo, kind+".json")
    with inside(src, "inputs_sha256.json").open("rb") as source, manifest.open("xb") as dest:
        shutil.copyfileobj(source, dest, 1024**2)
    digest = bundle.sha256_file(manifest)
    data = bundle.read_inputs(manifest, kind)
    index = inside(src, "volumes/volume_manifest.json")
    if index.exists():
        stage_volumes(src, repo, work, data, digest, bundle.read(index))
    else:
        stage_loose(src, repo, data)
    require(bundle.sha256_file(manifest) == digest, "Inputs manifest changed")
    bundle.verify_manifest(manifest, repo)
    return digest


def sim_dest(name, repo, work):
    """Map an archive name of the sim-env bundle to its staging location."""
    bundle.check_sim_name(name)
    if name.startswith(bundle.SIM_SRC):
        root, rel = Path(work)/"_sim"/"metadrive", name[len(bundle.SIM_SRC):]
    else:
        root, rel = Path(repo), name
    base = root.resolve()
    path = base/rel
    require(path.resolve() == path and path.is_relative_to(base), "Path escaped or linked")
    return path


def stage_sim_env(drive_root, repo, work):
    """Verify SHA-256 and safely unpack rmt-win-sim-env: sources to work/_sim/metadrive, agents into repo/cache."""
    src = inside(inside(Path(drive_root).resolve(), "datasets"), bundle.SIM_ENV)
    manifest = Path(work)/"_sim_inputs_sha256.json"
    Path(work).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inside(src, "inputs_sha256.json"), manifest)
    digest = bundle.sha256_file(manifest)
    marker = Path(work)/"_sim"/".staged_sha256"
    if marker.is_file() and marker.read_text().strip() == digest:
        return digest
    data = bundle.read_inputs(manifest, bundle.SIM_ENV)
    index = bundle.read(inside(src, "volumes/volume_manifest.json"))
    volumes, files = index["volumes"], data["files"]
    require(index["format"] == bundle.VOLUME_FORMAT and index["base_name"] == bundle.SIM_ENV
            and index["inputs_manifest_sha256"] == digest and index["volume_count"] == len(volumes)
            and index["total_files"] == data["file_count"] == sum(v["file_count"] for v in volumes)
            and index["total_bytes"] == data["total_bytes"]
            and index["total_archive_bytes"] == sum(v["bytes"] for v in volumes), "Sim-env volume manifest mismatch")
    temp = inside(work, "_stage")
    temp.mkdir(exist_ok=True)
    seen = set()
    for i, v in enumerate(volumes):
        name = f"part_{i:03d}.tar"
        require(name == v["name"] and v["file_count"] > 0 and v["group"] == "sim_env", "Invalid volume sequence")
        print("[STAGE]", bundle.SIM_ENV, name, flush=True)
        with tempfile.NamedTemporaryFile(dir=temp, suffix=".tar", delete=False) as out:
            path = Path(out.name)
        try:
            shutil.copyfile(inside(src, "volumes/"+name), path)
            require(path.stat().st_size == v["bytes"] and bundle.sha256_file(path) == v["sha256"],
                    f"Volume size or SHA-256 mismatch: {name}")
            entries = set()
            with tarfile.open(path, "r:") as archive:
                for member in archive:
                    mname = member.name
                    require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.issparse()
                            and mname in files and mname not in seen and mname not in entries
                            and member.size == files[mname]["size"], "Unexpected sim-env tar member")
                    dest = sim_dest(mname, repo, work)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    with archive.extractfile(member) as s, dest.open("xb") as o:
                        for block in iter(lambda: s.read(1024**2), b""):
                            h.update(block)
                            o.write(block)
                    require(h.hexdigest() == files[mname]["sha256"] and dest.stat().st_size == member.size,
                            f"Sim-env file SHA-256 mismatch: {mname}")
                    entries.add(mname)
            require(len(entries) == v["file_count"], "Volume coverage mismatch")
            seen.update(entries)
        finally:
            path.unlink(missing_ok=True)
    require(seen == files.keys(), "Incomplete sim-env volume set")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(digest)
    return digest


def stage(drive, work, mount, staged_code=None):
    validate_isolation(drive, "rmt-win-stage")
    drive, work = Path(drive).resolve(), Path(work).resolve()
    require(not work.is_relative_to(drive) and not work.is_relative_to(Path("/content/drive").resolve()),
            "Use local SSD")
    work.mkdir(parents=True, exist_ok=True)
    datasets = inside(drive, "datasets")
    repo, code = staged_code or stage_code(inside(datasets, bundle.CODE), work)
    bases = {}
    for part in mount.split("+"):
        kind = "rmt-win-base-" + part
        require(kind in (bundle.HISTORY, bundle.TARGETS), "Unknown base")
        src = inside(datasets, kind)
        bases[kind] = stage_base(src, repo, work, kind)
    return repo, dict(code_bundle_sha256=code, base_manifests=bases)


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    tmp.write_bytes(data)
    checksum = hashlib.sha256(data).hexdigest()
    require(bundle.sha256_file(tmp) == checksum, "Drive readback mismatch")
    os.replace(tmp, path)
    return checksum


def hardware():
    result = dict(host=platform.node(), cpu=platform.processor() or platform.machine(),
                  cores=os.cpu_count(), python=platform.python_version(), os=platform.system())
    if shutil.which("nvidia-smi"):
        result["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return result


def check_id(value):
    name = str(value)
    require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "Invalid shard id")
    return name


def plan(spec, mod):
    k, n = map(int, mod.split("/"))
    require(0 <= k < n, "Invalid shard-mod")
    rows = spec["shards"]
    ids = [check_id(s["id"]) for s in rows]
    require(ids and len(ids) == len(set(ids)), "Empty or duplicate shard ids")
    for s in rows:
        outputs = s["expected_outputs"]
        require(isinstance(outputs, list) and outputs and len(outputs) == len(set(outputs)) and
                all(bundle.safe(p) and p.endswith((".json", ".json.gz")) for p in outputs)
                and isinstance(s["args"], list) and isinstance(s["command_or_module"], str)
                and 0 <= s["est_minutes"] < math.inf, "Invalid shard spec")
    return ids, rows[k::n]


def run_command(s, repo, work, sim_python=None):
    out = inside(work, "out/"+str(s["id"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.rename(out.with_name(out.name+"-previous-"+uuid.uuid4().hex))
    out.mkdir()
    cmd = s["command_or_module"]
    prefix = [str(sim_python) if sim_python else sys.executable, "-B", "-X", "utf8"]
    if cmd.endswith(".py"):
        prefix.append(str(inside(repo, cmd)))
    elif cmd not in ("python", "python3", sys.executable):
        require(re.fullmatch(r"\w+(\.\w+)*", cmd), "Expected Python module or script")
        prefix += ["-m", cmd]
    args = [str(a).replace("{out}", str(out)).replace("{repo}", str(repo)) for a in s["args"]]
    pypath = str(repo) + (os.pathsep + str(Path(work)/"_sim"/"metadrive") if sim_python else "")
    proc = subprocess.run(prefix+args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", cwd=repo,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                                   PYTHONPATH=pypath, COLAB_OUT_DIR=str(out), COLAB_REPO_ROOT=str(repo)))
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout[-4000:], flush=True)
        if proc.stderr:
            print(proc.stderr[-6000:], file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, proc.args,
                                            output=proc.stdout, stderr=proc.stderr)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    return {p: bundle.read(inside(out, p)) for p in s["expected_outputs"]}


def feedback(outputs):
    hashes = []
    for obj in outputs.values():
        if isinstance(obj, dict):
            records = obj.get("query_ledger", obj.get("paid_feedback"))
            value = obj.get("paid_feedback_hash")
            if records is not None:
                actual = digest(records)
                require(value is None or value == actual, "Feedback digest mismatch")
                value = actual
            if value is not None:
                require(HASH.fullmatch(value), "Malformed feedback hash")
                hashes.append(value)
    return hashes[0] if len(hashes) == 1 else digest(sorted(hashes))


def load_pair(folder, name, expected):
    done = bundle.read(folder/f"shard_{name}.done.json")
    path = folder/f"shard_{name}.json.gz"
    require(done["status"] == "ok" and done["id"] == name and
            all(done[k] == v for k, v in expected.items()) and
            done["sha256"] == bundle.sha256_file(path), "Invalid checkpoint "+name)
    payload = bundle.read(path)
    require(payload["metadata"] == {k: v for k, v in done.items() if k != "sha256"}
            and done["paid_feedback_hash"] == feedback(payload["outputs"])
            and done["hardware"]["python"] and done["hardware"]["cpu"]
            and 0 <= done["elapsed_s"] < math.inf, "Invalid checkpoint metadata")
    return payload


def run(args, flush_hook=None, staged_code=None):
    start = time.monotonic()
    validate_isolation(args.drive_root, args.exp_name)
    spec = bundle.read(args.manifest)
    ids, selected = plan(spec, args.shard_mod)
    work = args.work_dir.resolve()
    repo, origin = stage(args.drive_root, work, args.mount_base, staged_code)
    if getattr(args, "mount_sim_env", False):
        origin["sim_env_manifest_sha256"] = stage_sim_env(args.drive_root, repo, work)
    base = inside(args.drive_root, "checkpoints/"+args.exp_name)
    folder = inside(base, "shards")
    origin.update(experiment=args.exp_name, manifest_sha256=digest(spec))
    status = dict(**origin, ids=ids, shard_mod=args.shard_mod, completed=[], stopped=False)
    suffix = args.shard_mod.replace("/", "-")
    progress = base/f"progress-{suffix}.json"

    def save():
        publish(progress, canonical(status))
        publish(base/"progress.json", canonical(status))

    if not args.dry_run:
        save()
    for s in selected:
        name = str(s["id"])
        expected = dict(**origin, shard_sha256=digest(s))
        try:
            load_pair(folder, name, expected)
        except (ValueError, KeyError, TypeError, OSError, EOFError, zlib.error):
            print("[ASSIGNED]", name, flush=True)
        else:
            print("[SKIP]", name, flush=True)
            status["completed"].append(name)
            continue
        if args.dry_run:
            continue
        remaining = args.max_wall_hours*3600 - (time.monotonic()-start)
        if remaining <= (args.safety_buffer_minutes+s["est_minutes"])*60:
            status["stopped"] = True
            save()
            print("[CHECKPOINT_STOP]", name, flush=True)
            if flush_hook:
                flush_hook()
            return 0
        t = time.monotonic()
        outputs = run_command(s, repo, work, getattr(args, "sim_python", None))
        meta = dict(**expected, id=name, hardware=hardware(), status="ok",
                    paid_feedback_hash=feedback(outputs), elapsed_s=time.monotonic()-t)
        payload = gzip.compress(canonical(dict(metadata=meta, outputs=outputs)), mtime=0)
        checksum = publish(folder/f"shard_{name}.json.gz", payload)
        publish(folder/f"shard_{name}.done.json", canonical(dict(**meta, sha256=checksum)))
        status["completed"].append(name)
        save()
    if not args.dry_run:
        save()
    return 0


def check_metrics(obj, allow_physical, binary=None):
    if isinstance(obj, list):
        for value in obj:
            check_metrics(value, allow_physical, binary)
    elif isinstance(obj, dict):
        declared = obj.get("binary_only", obj.get("pure_binary"))
        if declared is not None:
            require(type(declared) is bool, "Invalid channel flag")
        if binary is not True:
            if declared is True or obj.get("channel") in ("binary", "binary_only", "pure_binary"):
                binary = True
            elif declared is False or obj.get("channel") in ("joint", "continuous"):
                binary = False
        for key, value in obj.items():
            if key == "new_physical_calls":
                require(type(value) is int and value >= 0 and (allow_physical or value == 0), key)
            elif key == "nonfinite":
                require(type(value) is int and value == 0, key)
            elif key == "max_error":
                require(type(value) in (int, float) and 0 <= value < 1e-12, key)
            elif binary is not False and "rss_margin" in key.lower():
                raise ValueError("Binary RSS leakage")
            check_metrics(value, allow_physical, binary)
    elif isinstance(obj, float):
        require(math.isfinite(obj), "Nonfinite payload")


def verify_pull(pull_dir, expected_code_sha256=None, expected_base_manifest=None,
                allow_physical=False, allow_mixed_hardware=True):
    root = Path(pull_dir)
    folder = root/"shards"
    status = bundle.read(root/"progress.json")
    validate_isolation(root, status["experiment"])
    ids = [check_id(i) for i in status["ids"]]
    origin = {k: status[k] for k in ("experiment", "manifest_sha256", "code_bundle_sha256", "base_manifests")}
    bases = origin["base_manifests"]
    require(set(bases) in ({bundle.HISTORY}, {bundle.HISTORY, bundle.TARGETS})
            and all(HASH.fullmatch(v) for v in [*bases.values(), origin["manifest_sha256"],
                                                 origin["code_bundle_sha256"]]), "Incomplete provenance")
    if expected_code_sha256:
        require(expected_code_sha256 == origin["code_bundle_sha256"], "Code mismatch")
    if expected_base_manifest:
        paths = expected_base_manifest if isinstance(expected_base_manifest, list) else [expected_base_manifest]
        for path in paths:
            kind = bundle.read(Path(path))["base_name"]
            require(bases[kind] == bundle.sha256_file(path), "Base mismatch")
    required = {f"shard_{n}.{suffix}" for n in ids for suffix in ("json.gz", "done.json")}
    require(ids and len(set(ids)) == len(ids) and required == {
        p.name for p in folder.iterdir() if not p.name.endswith(".tmp")}, "Missing or extra shards")
    errors = []
    hw_counts = {}
    hw_details = {}
    for n in ids:
        data = load_pair(folder, n, origin)
        require(HASH.fullmatch(data["metadata"]["shard_sha256"]), "Shard fingerprint")
        hw = data["metadata"]["hardware"]
        hw_key = json.dumps(hw, sort_keys=True, ensure_ascii=False)
        hw_counts[hw_key] = hw_counts.get(hw_key, 0) + 1
        hw_details[hw_key] = hw
        outputs = data["outputs"]
        require(any(isinstance(o, dict) and {"new_physical_calls", "nonfinite"} <= o.keys()
                    for o in outputs.values()), "Missing shard counters")
        check_metrics(outputs, allow_physical)
        errors.extend(v["max_error"] for v in outputs.values() if isinstance(v, dict) and "max_error" in v)
    mixed = len(hw_counts) > 1
    if mixed and not allow_mixed_hardware:
        raise ValueError("Mixed hardware detected under --strict-same-hardware")
    provenance = [dict(hardware=hw_details[k], shards=hw_counts[k]) for k in sorted(hw_counts)]
    warning = (f"Mixed hardware provenance across {len(hw_counts)} environments "
               f"(allowed by default; numeric tolerance rtol={CROSS_HARDWARE_RTOL}, atol={CROSS_HARDWARE_ATOL})"
               if mixed else None)
    return dict(ok=True, shards=len(ids), integrity=True, isolation=True,
                independent_max_error=max(errors, default=None),
                error_checks=len(errors), allow_physical=allow_physical,
                allow_mixed_hardware=allow_mixed_hardware,
                mixed_hardware=mixed, hardware_provenance=provenance,
                hardware_warning=warning,
                cross_hardware_tolerance=dict(rtol=CROSS_HARDWARE_RTOL, atol=CROSS_HARDWARE_ATOL),
                **origin)


def main(argv=None, flush_hook=None, staged_code=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE))
    r.add_argument("--exp-name", required=True)
    r.add_argument("--manifest", type=Path, required=True)
    r.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    r.add_argument("--mount-base", choices=["history", "history+targets"], default="history")
    r.add_argument("--mount-sim-env", action="store_true", help="stage rmt-win-sim-env (MetaDrive sources + agents)")
    r.add_argument("--sim-python", type=Path, help="interpreter for shards (adds work/_sim/metadrive to PYTHONPATH)")
    r.add_argument("--shard-mod", default="0/1")
    r.add_argument("--max-wall-hours", type=float, default=11.2)
    r.add_argument("--safety-buffer-minutes", type=float, default=25)
    r.add_argument("--dry-run", action="store_true")
    v = sub.add_parser("verify-pull")
    v.add_argument("--pull-dir", required=True, type=Path)
    v.add_argument("--expected-code-sha256")
    v.add_argument("--expected-base-manifest", type=Path, action="append")
    v.add_argument("--allow-physical", action="store_true")
    v.add_argument("--strict-same-hardware", action="store_true")
    args = p.parse_args(argv)
    if args.action == "run":
        require(not args.sim_python or args.mount_sim_env, "--sim-python requires --mount-sim-env")
        require(all(math.isfinite(x) and x >= 0 for x in (args.max_wall_hours, args.safety_buffer_minutes)),
                "Invalid timeout")
        return run(args, flush_hook, staged_code)
    try:
        report = verify_pull(args.pull_dir, args.expected_code_sha256,
                             args.expected_base_manifest, args.allow_physical,
                             allow_mixed_hardware=not args.strict_same_hardware)
    except (OSError, ValueError, KeyError, TypeError, EOFError, AttributeError, zlib.error) as e:
        print(json.dumps(dict(ok=False, reason=str(e))))
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
