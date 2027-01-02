"""Local-only contracts for the private Colab workflow."""
import gzip
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from scripts import colab_bundle as b
from scripts import colab_runner as r


def put(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_code(tmp_path):
    put(tmp_path/"pyproject.toml")
    put(tmp_path/"scripts/hello.py")
    assert not b.safe("scripts/rclone.conf")
    for name in ("docs/a.py", "manuscript/a.py", "scripts/my_secret.py",
                 "scripts/__pycache__/file.py", "scripts/results/o.py", "tests/a.npy", "scripts/key_token.py",
                 "scripts/cache/tmp.py", "scripts/archive.pt", "experiments/data.json.gz"):
        put(tmp_path/name)
    data = b.build_code(tmp_path)
    assert data == b.build_code(tmp_path)
    folder = tmp_path/"cache/colab_bundle"/b.CODE
    path = folder/"code_bundle.tar.gz"
    assert path.stat().st_size == data["bundle_bytes"] < 10*1024**2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data["bundle_sha256"]
    with tarfile.open(path) as tf:
        assert tf.getnames() == ["pyproject.toml", "scripts/hello.py"]
        for item in tf:
            assert hashlib.sha256(tf.extractfile(item).read()).hexdigest() == data["files"][item.name]
    assert b.verify_manifest(folder/"code_manifest.json", tmp_path)["verified"] == 2


@pytest.mark.parametrize("bad", ["physical/target/b", "target/trials.json.gz", "measurements/x",
                                 "natural_dataset/y", "paid/x", "history/../target/x", "history/truth.json"])
def test_history_only(bad):
    b.assert_history_only(b.BANKS[1]+"models/safety.json.gz")
    with pytest.raises(ValueError):
        b.assert_history_only(b.M+bad)


@pytest.mark.parametrize(("kind", "name"), [
    (b.HISTORY, b.M + "contest.json.gz"),
    (b.TARGETS, b.M + "evaluation.json.gz"),
    (b.SIM_ENV, b.EXPERT),
])
def test_single_input_manifest(tmp_path, kind, name):
    path = put(tmp_path / name)
    files = {name: dict(size=1, sha256=b.sha256_file(path))}
    expected = b.write_inputs(tmp_path, kind, files)
    folder = tmp_path / "cache/colab_bundle" / kind
    manifest = folder / "inputs_sha256.json"
    assert list(folder.iterdir()) == [manifest]
    assert b.read_inputs(manifest, kind) == expected


def test_mapping(tmp_path):
    raw = r"F:\PyCharm 2024.3.2\work\META_LEARNING\results\bank"
    relative = r"results\manifold_transfer\measurements\x.json.gz"
    path = put(tmp_path/b.M/"inputs.json.gz", gzip.compress(json.dumps(
        dict(banks={raw:"A"}, files={relative:"B"})).encode()))
    before = path.read_bytes()
    mapped = r.load_inputs_mapping(tmp_path)
    assert mapped["banks"][tmp_path/"results/bank"] == "A"
    assert mapped["files"][tmp_path/b.M/"measurements/x.json.gz"] == "B"
    assert path.read_bytes() == before
    for bad in ("../x", r"results\..\p", r"F:\other\results\p", "/etc/passwd", r"\\host\x"):
        with pytest.raises(ValueError):
            r.resolve_sealed_path(bad, tmp_path)


@pytest.fixture
def drive(tmp_path):
    src = tmp_path/"src"
    put(src/"scripts/job.py", b"""import os, json, pathlib, sys
out = pathlib.Path(os.environ['COLAB_OUT_DIR'])
(out/'result.json').write_text(json.dumps(dict(nonfinite=0,new_physical_calls=0,
    query_ledger=[],max_error=1e-14, binary_only=True, index=sys.argv[1])))
""")
    d = tmp_path/"drive"
    b.build_code(src)
    shutil.copytree(src/"cache/colab_bundle", d/"datasets")
    for kind, name in [(b.HISTORY, b.M+"contest.json.gz"), (b.TARGETS, b.M+"evaluation.json.gz")]:
        folder = d/"datasets"/kind
        path = put(folder/name)
        b.write(folder/"inputs_sha256.json", dict(base_name=kind, file_count=1, total_bytes=1,
                files={name:dict(size=1,sha256=b.sha256_file(path))}))
    manifest = tmp_path/"manifest.json"
    b.write(manifest, dict(shards=[dict(id=str(i), command_or_module="scripts/job.py", args=[i],
            est_minutes=1, expected_outputs=["result.json"]) for i in range(3)]))
    return d


def test_verify_manifest(drive):
    folder = drive/"datasets"/b.HISTORY
    path = folder/b.M/"contest.json.gz"
    manifest = folder/"inputs_sha256.json"
    assert b.verify_manifest(manifest, folder, 1)["verified"] == 1
    path.write_bytes(b"y")
    with pytest.raises(ValueError):
        b.verify_manifest(manifest, folder)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        b.verify_manifest(manifest, folder)


def invoke(d, *extra, flush=None):
    return r.main(["run", "--drive-root", str(d), "--exp-name", "rmt-win-test",
                   "--manifest", str(d.parent/"manifest.json"), "--work-dir", str(d.parent/"work"),
                   *extra], flush_hook=flush)


@pytest.fixture
def packed_drive(drive):
    for base in ("history", "targets"):
        pack_fixture(drive, base)
    return drive


def test_missing_volume_index_stops_before_staging_loose_files(drive):
    with pytest.raises(FileNotFoundError, match="volume_manifest.json"):
        invoke(drive, "--dry-run")
    assert not list((drive.parent / "work").glob("repo-*/results"))


def test_run(packed_drive, capsys):
    drive = packed_drive
    root = drive/"checkpoints/rmt-win-test"
    shards = root/"shards"
    assert invoke(drive, "--dry-run", "--mount-base", "history+targets") == 0
    assert not root.exists()
    calls = []
    assert invoke(drive, "--max-wall-hours", "0", flush=lambda:calls.append(1)) == 0
    assert calls and "[CHECKPOINT_STOP]" in capsys.readouterr().out
    assert list(root.glob("progress*.json")) == [root / "progress.json"]
    put(shards/"shard_1.json.gz.tmp")
    assert invoke(drive, "--shard-mod", "0/2") == 0
    assert {p.name for p in shards.glob("*.done.json")} == {"shard_0.done.json", "shard_2.done.json"}
    check = ["verify-pull","--pull-dir",str(root)]
    assert r.main(check) == 1
    assert invoke(drive, "--shard-mod", "1/2") == 0
    assert b.read(root / "progress-0-2.json")["completed"] == ["0", "2"]
    assert b.read(root / "progress-1-2.json")["completed"] == ["1"]
    assert len(list(shards.glob("*.done.json"))) == 3
    capsys.readouterr()
    assert invoke(drive) == 0
    assert capsys.readouterr().out.count("[SKIP]") == 3
    code = b.read(drive/"datasets"/b.CODE/"code_manifest.json")["bundle_sha256"]
    assert r.main(check+["--expected-code-sha256",code,"--expected-base-manifest",
                         str(drive/"datasets"/b.HISTORY/"inputs_sha256.json")]) == 0
    assert r.main(check+["--expected-code-sha256","0"*64]) == 1
    artifact = shards/"shard_0.json.gz"
    receipt = shards/"shard_0.done.json"
    put(artifact, b"bad")
    assert r.main(check) == 1
    assert invoke(drive) == 0
    assert r.main(check) == 0
    original = b.read(artifact)
    for key, value in [("nonfinite", 1), ("new_physical_calls", 3), ("max_error", 1e-12),
                       ("ledger",[dict(rss_margin=None)])]:
        data = json.loads(json.dumps(original))
        data["outputs"]["result.json"][key] = value
        put(artifact, gzip.compress(r.canonical(data)))
        b.write(receipt, dict(**data["metadata"],sha256=b.sha256_file(artifact)))
        assert r.main(check) == 1
        if key == "new_physical_calls":
            assert r.main(check+["--allow-physical"]) == 0


def test_isolation(tmp_path):
    for path, name in [(tmp_path/"av-causal-risk", "rmt-win-x"), (tmp_path, "test"),
                       (tmp_path,"rmt-win-.."),(tmp_path,r"rmt-win-a\b"),(tmp_path,"rmt-win-a/b")]:
        with pytest.raises(ValueError):
            r.validate_isolation(path, name)


def test_notebook(packed_drive, capsys):
    text = (Path(__file__).resolve().parents[2]/"scripts/colab_launcher.ipynb").read_text(encoding="utf8")
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and "rmt-win-" in text
    assert all(x in text for x in ("MAX_WALL_HOURS = 23.0", "DRY_RUN = True", "volume_manifest.json"))
    assert not any(x in text.lower() for x in ("av-causal-risk","secret","token","rclone.conf","credential"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 5
    for c in cells:
        assert c["execution_count"] is None and not c["outputs"]
        compile("".join(c["source"]), "launcher", "exec")
    summary = compile("".join(cells[-1]["source"]), "summary", "exec")

    def check_summary(mod, completed):
        exec(summary, dict(ROOT=packed_drive, EXP_NAME="rmt-win-test", SHARD_MOD=mod,
                           DRY_RUN=False, flushed=False, runner=r, json=json))
        assert f"'completed': {completed}" in capsys.readouterr().out

    assert invoke(packed_drive) == 0
    check_summary("0/1", ["0", "1", "2"])
    assert invoke(packed_drive, "--shard-mod", "0/2") == 0
    assert invoke(packed_drive, "--shard-mod", "1/2") == 0
    check_summary("0/2", ["0", "2"])
    check_summary("1/2", ["1"])


def test_reject_modified_archive_and_history_injection(drive):
    folder = drive/"datasets"/b.HISTORY
    path = folder/"inputs_sha256.json"
    data = b.read(path)
    data["files"] = {b.M+"measurements/hidden.json":next(iter(data["files"].values()))}
    b.write(path, data)
    with pytest.raises(ValueError, match="history input"):
        invoke(drive)
    put(drive/"datasets"/b.CODE/"code_bundle.tar.gz", b"bad")
    with pytest.raises(ValueError, match="archive"):
        invoke(drive)


def test_feedback_and_nested_binary():
    with pytest.raises(ValueError, match="Feedback"):
        r.feedback({"audit":dict(query_ledger=[1],paid_feedback_hash="0"*64)})
    with pytest.raises(ValueError, match="RSS"):
        r.check_metrics(dict(binary_only=True, rows=[dict(channel="joint",rss_margin=1)]), False)
    r.check_metrics(dict(channel="continuous", rss_margin=1), False)
    with pytest.raises(ValueError):
        r.check_metrics(dict(x=float("nan")), False)


def pack_fixture(drive, base):
    folder = drive/"datasets"/("rmt-win-base-"+base)
    return b.pack_volumes(folder, base, drive/"datasets", 1, 1)


def test_lossless_volumes(drive):
    history = pack_fixture(drive, "history")
    assert history == pack_fixture(drive, "history")
    assert history["volume_count"] == history["total_files"] == 1
    folder = drive/"datasets"/b.TARGETS
    manifest = folder/"inputs_sha256.json"
    data = b.read(manifest)
    for name, size in [("results/z", 600000), ("results/a", 600000),
                       ("natural_dataset/z", 400000), ("natural_dataset/b", 2**20+1),
                       ("natural_dataset/a", 400000)]:
        path = put(folder/name, b"\x83"*size)
        data["files"][name] = dict(size=size, sha256=b.sha256_file(path))
        data["total_bytes"] += size
        data["file_count"] += 1
    b.write(manifest, data)
    index = pack_fixture(drive, "targets")
    assert index == pack_fixture(drive, "targets")
    assert index["inputs_manifest_sha256"] == b.sha256_file(manifest)
    assert index["volume_count"] == 5
    assert index["total_archive_bytes"] == sum(v["bytes"] for v in index["volumes"])
    assert index["total_bytes"] == data["total_bytes"]
    names = []
    for i, v in enumerate(index["volumes"]):
        assert v["name"] == f"part_{i:03d}.tar"
        assert v["group"] == ("natural_dataset" if i < 3 else "results")
        path = folder/"volumes"/v["name"]
        assert path.stat().st_size == v["bytes"]
        assert b.sha256_file(path) == v["sha256"]
        with tarfile.open(path, "r:") as tf:
            assert len(tf.getnames()) == v["file_count"]
            if i == 1:
                assert v["bytes"] > 2**20 and tf.getnames() == ["natural_dataset/b"]
            else:
                assert v["bytes"] <= 2**20
            for item in tf:
                assert item.mtime == item.uid == item.gid == 0
                assert item.uname == item.gname == ""
                assert item.mode == (folder/item.name).stat().st_mode & 0o777
                names.append(item.name)
    assert names == sorted(data["files"])
    # Corrupt loose files to prove staging preferred the archives.
    put(folder/"results/a", b"wrong")
    put(drive/"datasets"/b.HISTORY/b.M/"contest.json.gz", b"wrong")
    work = drive.parent/"work"
    repo, origin = r.stage(drive, work, "history+targets")
    for kind in (b.HISTORY, b.TARGETS):
        path = drive/"datasets"/kind/"inputs_sha256.json"
        assert origin["base_manifests"][kind] == b.sha256_file(path)
        for name, meta in b.read(path)["files"].items():
            assert b.sha256_file(repo/name) == meta["sha256"]
    assert not list((work/"_stage").glob("*.tar"))


def test_volume_corruption(drive):
    folder = drive/"datasets"/b.HISTORY
    pack_fixture(drive, "history")
    part = folder/"volumes/part_000.tar"
    buf = bytearray(part.read_bytes())
    buf[512] ^= 1
    part.write_bytes(buf)
    with pytest.raises(ValueError, match="Volume size or SHA-256"):
        invoke(drive, "--dry-run")
    assert not list((drive.parent/"work/_stage").glob("*.tar"))
    path = folder/"volumes/volume_manifest.json"
    index = b.read(path)
    index["volumes"][0]["sha256"] = b.sha256_file(part)
    b.write(path, index)
    with pytest.raises(ValueError, match="Size or SHA-256"):
        invoke(drive, "--dry-run")
    index["inputs_manifest_sha256"] = "0"*64
    b.write(path, index)
    with pytest.raises(ValueError, match="Volume manifest"):
        invoke(drive, "--dry-run")


def test_pack_history_guard(drive):
    folder = drive/"datasets"/b.HISTORY
    path = folder/"inputs_sha256.json"
    data = b.read(path)
    data["files"] = {b.M+"target/hidden.json": next(iter(data["files"].values()))}
    b.write(path, data)
    with pytest.raises(ValueError, match="history input"):
        pack_fixture(drive, "history")
    assert not (folder/"volumes").exists()


def test_pack_rejects_changed_bytes_and_duplicate_keys(drive):
    folder = drive/"datasets"/b.HISTORY
    put(folder/b.M/"contest.json.gz", b"z")
    with pytest.raises(ValueError, match="Input SHA-256"):
        pack_fixture(drive, "history")
    assert not (folder/"volumes/volume_manifest.json").exists()
    put(folder/"inputs_sha256.json", b'{"files":{"a":1,"a":2}}')
    with pytest.raises(ValueError, match="Duplicate"):
        pack_fixture(drive, "history")


@pytest.mark.parametrize("name,kind", [
    ("../evil.txt", tarfile.REGTYPE), ("/evil.txt", tarfile.REGTYPE),
    ("C:/evil.txt", tarfile.REGTYPE), (r"..\evil.txt", tarfile.REGTYPE),
    ("link", tarfile.SYMTYPE), ("link", tarfile.LNKTYPE)])
def test_unsafe_tar(tmp_path, name, kind):
    path = tmp_path/"unsafe.tar"
    with tarfile.open(path, "w:") as tf:
        member = tarfile.TarInfo(name)
        member.type = kind
        if kind != tarfile.REGTYPE:
            member.linkname = "../evil.txt"
        tf.addfile(member, io.BytesIO())
    with pytest.raises(ValueError):
        r.safe_extract_tar(path, tmp_path/"dest")
    assert not (tmp_path/"evil.txt").exists()


def test_verify_pull_mixed_hardware_policy(packed_drive, capsys):
    drive = packed_drive
    root = drive/"checkpoints/rmt-win-test"
    shards = root/"shards"
    assert invoke(drive) == 0
    artifact = shards/"shard_1.json.gz"
    receipt = shards/"shard_1.done.json"
    payload = b.read(artifact)
    payload["metadata"]["hardware"] = dict(
        python="3.13.18", platform="Linux-6.6", cpu=12, gpu="NVIDIA L4"
    )
    put(artifact, gzip.compress(r.canonical(payload), mtime=0))
    b.write(receipt, dict(**payload["metadata"], sha256=b.sha256_file(artifact)))
    capsys.readouterr()
    assert r.main(["verify-pull", "--pull-dir", str(root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["allow_mixed_hardware"] is True
    assert report["mixed_hardware"] is True
    assert report["hardware_warning"] and len(report["hardware_provenance"]) == 2
    assert report["cross_hardware_tolerance"] == dict(rtol=1e-4, atol=1e-4)
    assert r.main(["verify-pull", "--pull-dir", str(root), "--strict-same-hardware"]) == 1
    denied = json.loads(capsys.readouterr().out)
    assert denied["ok"] is False and "Mixed hardware" in denied["reason"]


