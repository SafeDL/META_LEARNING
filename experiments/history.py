"""Model version and verified historical response archives."""

import hashlib
from pathlib import Path

from testing_methods.common.response import archive_fingerprints

from .storage import load_archive, read_json


def model_version(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_training_archives(manifest_path, kind, held_family=None):
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    history = []
    for entry in manifest["archives"]:
        if entry["scenario"] != kind:
            continue
        archive = load_archive(manifest_path.parent / entry["path"])
        if archive.role != "history" or archive.source_id != entry["source_id"]:
            raise ValueError("Construction manifest differs from archive identity")
        if archive.scenarios[0].kind != kind:
            raise ValueError("Construction archive belongs to another functional scenario")
        if archive_fingerprints([archive])[archive.source_id] != entry["fingerprint"]:
            raise ValueError("Construction archive changed after registration")
        if held_family is None or archive.family != held_family:
            archive.continuous_margin
            history.append(archive)
    if not history or len({a.source_id for a in history}) != len(history):
        raise ValueError("Construction requires nonempty, distinct historical sources")
    return history
