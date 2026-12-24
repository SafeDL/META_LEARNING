"""Fetch the source revisions and published weights recorded in the ADS manifest."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from controllers.metadrive.published import CACHE, MANIFEST, checked_file, retained_manifest
from experiments.collection.metadrive.gate_zero import source_revision


def fetch_repo(name, source):
    path = CACHE / name
    if not path.exists():
        subprocess.run(["git", "init", "--quiet", str(path)], check=True)
        subprocess.run(
            ["git", "-C", str(path), "remote", "add", "origin", source["url"]], check=True
        )
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"], capture_output=True
    )
    if head.returncode:
        subprocess.run(
            ["git", "-C", str(path), "fetch", "--depth=1", source["url"], source["commit"]],
            check=True,
        )
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"], check=True)
    source_revision(name, source["commit"])


def fetch_artifact(artifact):
    path = CACHE / artifact["path"]
    if path.exists() or not ("url" in artifact or "archive_url" in artifact):
        checked_file(artifact)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        if "archive_url" in artifact:
            with TemporaryFile() as archive:
                with urlopen(artifact["archive_url"], timeout=90) as response:
                    shutil.copyfileobj(response, archive)
                with (
                    ZipFile(archive) as bundle,
                    bundle.open(artifact["member"]) as model,
                    staging.open("wb") as out,
                ):
                    shutil.copyfileobj(model, out)
        else:
            with urlopen(artifact["url"], timeout=90) as response, staging.open("wb") as out:
                shutil.copyfileobj(response, out)
        if hashlib.sha256(staging.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Unexpected download digest for {path}")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def main(all_sources=False, architectures=False):
    manifest = (
        json.loads(MANIFEST.read_text()) if all_sources or architectures else retained_manifest()
    )
    if architectures:
        from controllers.metadrive.skill_transfer import ASAP_COMMIT, ASAP_REPO, ASAP_WEIGHT

        cdt = manifest["profiles"]["md_cdt"]
        manifest = {
            "repositories": {
                name: manifest["repositories"][name] for name in ("metadrive", *cdt["sources"])
            },
            "profiles": {"cdt": cdt, "asap": {"checkpoint": ASAP_WEIGHT}},
        }
        manifest["repositories"]["asaprl"] = {"url": ASAP_REPO, "commit": ASAP_COMMIT}
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, source in manifest["repositories"].items():
        fetch_repo(name, source)
    for profile in manifest["profiles"].values():
        for field in ("config", "checkpoint"):
            if profile.get(field):
                fetch_artifact(profile[field])


def formal_candidates():
    from controllers.metadrive.macro_dqn import DI_ENGINE_SOURCE, SOURCE, WEIGHT

    manifest = json.loads(MANIFEST.read_text())
    profiles = manifest["profiles"] | manifest["candidates"]
    coptidice = json.loads(MANIFEST.with_name("osrl_candidates.json").read_text())["coptidice"]
    names = (*manifest["retained"], "md_cdt", "md_ppo_hist")
    registered = [profiles[name] for name in names]
    repositories = {"metadrive", "DSRL", "OSRL"}
    for profile in registered:
        repositories.update(profile["sources"])
    for name in sorted(repositories):
        fetch_repo(name, manifest["repositories"][name])
    fetch_repo("DI-drive", SOURCE)
    fetch_repo("DI-engine", DI_ENGINE_SOURCE)
    for entry in (*registered, coptidice, {"checkpoint": WEIGHT}):
        for key in ("checkpoint", "config"):
            if entry.get(key):
                fetch_artifact(entry[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--all-sources", action="store_true", help="Restore sources for the historical audits"
    )
    options.add_argument(
        "--architectures", action="store_true", help="Restore CDT and the ASAP-RL roundabout actor"
    )
    options.add_argument("--formal-candidates", action="store_true", help="Restore the formal candidate sources")
    args = parser.parse_args()
    if args.formal_candidates:
        formal_candidates()
    else:
        main(args.all_sources, args.architectures)
