"""rmt-win-sim-env 打包白名单、暂存哈希与冒烟比对契约（仅小型合成夹具）。"""
import copy
import hashlib
import json
import shutil
import sys

import pytest

from scripts import colab_bundle as b
from scripts import colab_runner as r
from scripts import colab_sim_smoke as smoke


def put(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def fixture(tmp_path, extra=()):
    """合成 repo 与 metadrive 源码树。"""
    repo, src = tmp_path/"repo", tmp_path/"metadrive_src"
    put(src/"metadrive/__init__.py", b"")
    put(src/"metadrive/version.py", b'VERSION = "0.4.3"\n')
    put(src/"metadrive/core.py", b"print(1)\n")
    put(src/"setup.py", b"# setup\n")
    for junk in ("metadrive/__pycache__/a.cpython-310.pyc", ".git/HEAD", ".idea/w.xml", "metadrive/x.pyd",
                 "metadrive/y.dll", "tool.exe", "metadrive.egg-info/PKG-INFO"):
        put(src/junk)
    agents = repo/"cache/metadrive_agents"
    put(agents/"AIM/w.npz", b"aim")
    put(agents/"TS2C/egpo/bc.npz", b"bc")
    put(agents/"OSRL/net.py", b"# net\n")
    put(agents/"metadrive/metadrive/examples/ppo_expert/expert_weights.npz", b"expert")
    put(agents/"metadrive/metadrive/other.py", b"no")  # 旧 clone 仅取 expert_weights.npz
    put(agents/"runtime/Scripts/python.exe")
    put(agents/"physics_runtime/x.bin")
    for name, data in extra:
        put(repo/name, data)
    catalog = dict(profiles={"ppo": dict(checkpoint=dict(
        path="metadrive/metadrive/examples/ppo_expert/expert_weights.npz",
        sha256=hashlib.sha256(b"expert").hexdigest()))},
        candidates={"absent": dict(checkpoint=dict(path="AIM/missing.npz", sha256="0"*64))})
    put(repo/"controllers/metadrive/sources.json", json.dumps(catalog).encode())
    return repo, src


def test_whitelist(tmp_path):
    repo, src = fixture(tmp_path)
    data = b.build_sim_env(repo, src)
    names = set(data["files"])
    assert names == {
        "sim_src/metadrive/metadrive/__init__.py",
        "sim_src/metadrive/metadrive/version.py", "sim_src/metadrive/metadrive/core.py", "sim_src/metadrive/setup.py",
        "cache/metadrive_agents/AIM/w.npz", "cache/metadrive_agents/TS2C/egpo/bc.npz",
        "cache/metadrive_agents/OSRL/net.py", b.EXPERT}
    assert data["registered_weights"] == dict(present=["ppo:checkpoint"], missing=["absent:checkpoint"])
    assert data["sources"]["metadrive"]["version"] == "0.4.3"
    assert data == b.build_sim_env(repo, src)  # 幂等
    for n in ("cache/metadrive_agents/runtime/Scripts/python.exe", "cache/metadrive_agents/physics_runtime/x.bin"):
        assert n not in names


@pytest.mark.parametrize("bad", [
    "cache/metadrive_agents/runtime/a.py", "cache/metadrive_agents/AIM/runtime/a.py",
    "cache/metadrive_agents/physics_runtime/a.py", "cache/metadrive_agents/metadrive/metadrive/other.py",
    "cache/metadrive_agents/AIM/a.exe", "sim_src/metadrive/a.dll", "sim_src/metadrive/b.pyd", "sim_src/metadrive/c.pyc",
    "sim_src/metadrive/.git/HEAD", "sim_src/metadrive/__pycache__/a.py", "sim_src/metadrive/../x", "sim_src\\metadrive\\a.py",
    "sim_src/metadrive/client_secret.json", "sim_src/metadrive/rclone.conf", "cache/other/a.py", "results/a.json",
    "/abs/a.py", "C:/a.py", "sim_src/metadrive/a b./c"])
def test_blocked_names(bad):
    with pytest.raises(ValueError):
        b.check_sim_name(bad)


def test_registered_outside_whitelist_conflicts(tmp_path):
    repo, src = fixture(tmp_path)
    cat = json.loads((repo/"controllers/metadrive/sources.json").read_text())
    put(repo/"cache/metadrive_agents/HACO/w.npz", b"h")
    cat["candidates"]["stray"] = dict(checkpoint=dict(path="HACO/w.npz", sha256="0"*64))
    (repo/"controllers/metadrive/sources.json").write_text(json.dumps(cat))
    with pytest.raises(ValueError):
        b.build_sim_env(repo, src)


def test_registered_digest_mismatch(tmp_path):
    repo, src = fixture(tmp_path)
    put(repo/b.EXPERT, b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        b.build_sim_env(repo, src)


@pytest.mark.parametrize("padding", [0, 1024**2 - 6])
def test_sensitive_content(tmp_path, padding):
    repo, src = fixture(tmp_path)
    put(src/"metadrive/leak.py", b" "*padding + b"T='ghp_" + b"a"*36 + b"'\n")
    with pytest.raises(ValueError, match="Sensitive"):
        b.build_sim_env(repo, src)
    # base64 图片中偶然出现的 "1//" 不应误报
    (src/"metadrive/leak.py").write_bytes(b"A1//" + b"B"*40)
    b.build_sim_env(repo, src)


def test_sim_manifest_rejects_duplicate_keys(tmp_path):
    repo, src = fixture(tmp_path)
    b.build_sim_env(repo, src)
    manifest = repo/"cache/colab_bundle"/b.SIM_ENV/"inputs_sha256.json"
    text = manifest.read_text(encoding="utf8")
    manifest.write_text('{"base_name": "duplicate",' + text[1:], encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate manifest key"):
        b.pack_sim_env(repo, src)


def test_pack_stage_roundtrip(tmp_path):
    repo, src = fixture(tmp_path)
    data = b.build_sim_env(repo, src)
    vol = b.pack_sim_env(repo, src)
    folder = repo/"cache/colab_bundle"/b.SIM_ENV
    assert vol["format"] == b.VOLUME_FORMAT and vol["volume_count"] == 1 and vol["total_files"] == len(data["files"])
    tar = folder/"volumes/part_000.tar"
    assert vol["volumes"][0]["sha256"] == hashlib.sha256(tar.read_bytes()).hexdigest()
    first = tar.read_bytes()
    b.pack_sim_env(repo, src)
    assert tar.read_bytes() == first  # 确定性
    drive = tmp_path/"drive"
    dest = drive/"datasets"/b.SIM_ENV
    shutil.copytree(folder, dest)
    work, stage_repo = tmp_path/"work", tmp_path/"stage_repo"
    stage_repo.mkdir()
    digest = r.stage_sim_env(drive, stage_repo, work)
    assert digest == b.sha256_file(folder/"inputs_sha256.json")
    for name, meta in data["files"].items():
        assert b.sha256_file(stage_repo / name) == meta["sha256"]
    assert r.stage_sim_env(drive, stage_repo, work) == digest
    (stage_repo / b.EXPERT).write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        r.stage_sim_env(drive, stage_repo, work)

    fresh = tmp_path / "fresh"
    assert r.stage_sim_env(drive, fresh, work) == digest
    assert (fresh / b.EXPERT).read_bytes() == b"expert"
    job = dict(id="sim", command_or_module="python", expected_outputs=["v.json"],
               args=["-c", "from metadrive.version import VERSION; import json, os, pathlib; "
                     "(pathlib.Path(os.environ['COLAB_OUT_DIR'])/'v.json').write_text(json.dumps(VERSION))"])
    assert r.run_command(job, fresh, work, sys.executable) == {"v.json": "0.4.3"}


@pytest.mark.parametrize("tamper", ["archive", "member", "group"])
def test_stage_rejects_tamper(tmp_path, tamper):
    repo, src = fixture(tmp_path)
    b.build_sim_env(repo, src)
    b.pack_sim_env(repo, src)
    folder = repo/"cache/colab_bundle"/b.SIM_ENV
    drive = tmp_path/"drive"
    dest = drive/"datasets"/b.SIM_ENV
    (dest/"volumes").mkdir(parents=True)
    (dest/"inputs_sha256.json").write_bytes((folder/"inputs_sha256.json").read_bytes())
    index = b.read(folder/"volumes/volume_manifest.json")
    raw = bytearray((folder/"volumes/part_000.tar").read_bytes())
    if tamper == "group":
        index["volumes"][0]["group"] = "results"
    else:
        raw[512] ^= 1
        if tamper == "member":
            index["volumes"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    b.write(dest/"volumes/volume_manifest.json", index)
    (dest/"volumes/part_000.tar").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Unexpected tar input" if tamper == "group" else "mismatch"):
        r.stage_sim_env(drive, tmp_path/"stage_repo", tmp_path/"work")
    assert not (tmp_path / "stage_repo" / (b.SIM_ENV + ".json")).exists()
    assert not list((tmp_path/"work/_stage").glob("*.tar"))


def test_sim_python_requires_mount(tmp_path):
    manifest = tmp_path/"m.json"
    manifest.write_text(json.dumps(dict(shards=[])))
    with pytest.raises(ValueError):
        r.main(["run", "--exp-name", "rmt-win-x", "--manifest", str(manifest), "--sim-python", "python"])


def episodes():
    return dict(episodes=[
        dict(name="a", crash=False, out_of_road=False, steps=3, end_xy=[1.0, 2.0], route_completion=0.5,
             speeds_kmh=[1.0, 2.0, 3.0]),
        dict(name="b", crash=True, out_of_road=False, steps=2, end_xy=[5.0, 6.0], route_completion=0.1,
             speeds_kmh=[10.0, 20.0])], nonfinite=0, new_physical_calls=2, steps_per_s=100.0)


def test_compare_aligned_and_mismatch(tmp_path, capsys):
    local = episodes()
    colab = copy.deepcopy(local)
    colab["steps_per_s"] = 7.0
    colab["episodes"][0]["speeds_kmh"] = [1.00001, 2.0, 3.00002]  # 在 rtol/atol=1e-4 内
    colab["episodes"][1]["end_xy"] = [5.00005, 6.0]
    rep = smoke.compare(local, colab)
    assert rep["ok"] and all(x["ok"] for x in rep["rows"])
    (tmp_path/"l.json").write_text(json.dumps(local))
    (tmp_path/"c.json").write_text(json.dumps(colab))
    assert smoke.main(["--compare", str(tmp_path/"l.json"), str(tmp_path/"c.json")]) == 0
    assert "[ALIGNED]" in capsys.readouterr().out
    flipped = copy.deepcopy(local)
    flipped["episodes"][1]["crash"] = False
    assert not smoke.compare(local, flipped)["ok"]
    drift = copy.deepcopy(local)
    drift["episodes"][0]["speeds_kmh"][1] += 0.01
    assert not smoke.compare(local, drift)["ok"]
    short = copy.deepcopy(local)
    short["episodes"][0]["steps"] = 4
    assert not smoke.compare(local, short)["ok"]
    bad = copy.deepcopy(local)
    bad["nonfinite"] = 1
    assert not smoke.compare(local, bad)["ok"]
    missing = copy.deepcopy(local)
    missing["episodes"].pop()
    assert not smoke.compare(local, missing)["ok"]
    (tmp_path/"d.json").write_text(json.dumps(flipped))
    assert smoke.main(["--compare", str(tmp_path/"l.json"), str(tmp_path/"d.json")]) == 1
    assert "[MISMATCH]" in capsys.readouterr().out
