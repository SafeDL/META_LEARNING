"""Render six paid GMM discoveries on their native maps without advancing physics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from experiments.manifold_transfer import naturalistic_gmm as gmm
from experiments.manifold_transfer.naturalistic_gmm_bank import trajectory_digest
from experiments.manifold_transfer.naturalistic_gmm_scenes import MAPS, flip_rate
from experiments.plotting.animation import save_gif
from experiments.plotting.manuscript import AUDITS_DIR
from experiments.plotting.manuscript.data import RESULTS_DIR, load_result
from experiments.plotting.manuscript.metadrive_replays import (
    GIF_DIR,
    _build_replay_from_native,
    _capture_map_batch,
    _plot_view,
    _scale_bar,
)
from experiments.plotting.manuscript.theme import (
    INK,
    METHOD_STYLE,
    apply_ieee_style,
    check_forbidden_text,
)
from experiments.plotting.replays.artwork import (
    EGO,
    OTHER,
    TRAFFIC,
    add_vehicles,
    paint_map,
    update_vehicles,
)
from experiments.plotting.replays.metadrive_camera import HORIZONTAL_FOV_DEG
from experiments.plotting.style import REPLAY_FRAME_SIZE, plt
from experiments.storage import read_json, sha256_file, write_json

GMM_DIR = RESULTS_DIR / "naturalistic_gmm"
SEED, PREFIX, BUDGET = 11, 20, 180
ARMS = ("manifold", "hyperbo", "huang_bo_rf", "random")

# Visually selected from distinct post-prefix hits with one ego collision, no
# background contact, 1.5–8 s duration and no steering reversals. Last field
# is camera azimuth relative to the ego heading, in degrees.
CASES = {
    gmm.LVD: ("di_drive_macro_dqn", 308, -22),
    gmm.CUT: ("cbf_qp", 728, 0),
    gmm.MERGE: ("frenet_lattice", 23, -5),
    gmm.SCP: ("frenet_lattice", 366, 6),
    gmm.LEFT: ("coptidice", 820, 8),
    gmm.ROUND: ("md_ppo_hist", 397, 11),
}


def _paid_recall(ledgers, row, labels, scene, ads):
    """Check the individual paid reveals against native outcomes and the sealed summary."""
    curves = {}
    for arm in ARMS:
        entry, = [v for v in ledgers if v["specification"]["mode"] == "discovery"
                  and v["specification"]["arm"] == arm]
        spec = entry["specification"]
        queries = entry["query_ledger"]
        indices = [q["index"] for q in queries]
        hits = np.array([q["feedback"]["collision"] for q in queries], dtype=bool)
        summary = row["methods"][arm]
        if not (
            (spec["scene"], spec["ads"], spec["seed"], spec["budget"]) == (scene, ads, SEED, BUDGET)
            and [q["call"] for q in queries] == list(range(1, BUDGET + 1))
            and len(set(indices)) == BUDGET and min(indices) >= 0
            and indices[:PREFIX] == spec["initial"] == row["initial"]
            and indices == entry["result"]["selected_indices"] == summary["selected_indices"]
            and np.array_equal(hits, labels[indices])
            and (np.flatnonzero(hits) + 1).tolist() == summary["hits_at"]
            and labels.sum() == row["total_collisions"] > 0
        ):
            raise ValueError(f"Discovery evidence mismatch for {scene}, {ads}, {arm}")
        recall = hits.cumsum() / labels.sum()
        np.testing.assert_allclose(recall[PREFIX:].mean(), summary["aurc"], atol=1e-12, rtol=0)
        curves[METHOD_STYLE[arm]["label"]] = recall.tolist()
    return curves


def _load_case(scene, report):
    ads, index, azimuth = CASES[scene]
    display = gmm.ADS[ads]
    title = report["scenes"][scene]
    row, = [r for r in report["rows"]["discovery"]
            if (r["scene"], r["ads"], r["seed"]) == (scene, display, SEED)]
    paid = GMM_DIR / "paid" / scene / ads / str(SEED) / "search.json.gz"
    bank = GMM_DIR / "banks" / scene / "target" / ads
    if sha256_file(paid) != report["files"][f"{scene}/{display}/{SEED}"]["search"]["sha256"]:
        raise ValueError(f"Changed search ledger for {title}")
    ledgers = read_json(paid)["ledgers"]
    trials_path = bank / "trials.json.gz"
    if {entry["specification"]["trials"] for entry in ledgers} != {sha256_file(trials_path)}:
        raise ValueError(f"Changed native trials for {title}")
    trials = read_json(trials_path)
    labels = np.array([t["collision"] for t in trials], dtype=bool)
    curves = _paid_recall(ledgers, row, labels, scene, ads)
    # Each index is unique within an arm, including the paid prefix.
    k = row["methods"]["manifold"]["selected_indices"].index(index) + 1
    trial = trials[index]
    record, = [r for r in read_json(bank / "replays.json.gz") if r["index"] == index]
    native = trial | record
    gmm.validate(native, report["inputs"]["bank_registration.json"], scene, ads, trial["row"])
    if not (
        trial["index"] == index and k > PREFIX and trial["collision"] and not trial["background_contact"]
        and 1.5 <= trial["seconds"] <= 8 and len(trial["contacts"]) == 1
        and trial["contacts"][0][0] == trial["steps"] and len(trial["contacts"][0][1]) == 1
        and trajectory_digest(record["trace"], record["actions"]) == trial["trace_sha256"]
        and flip_rate(record["trace"], True) == trial["steering_flip_rate"] == 0
    ):
        raise ValueError(f"Invalid showcase case for {title}")
    filename = ("inD_LTAP_OD" if scene == gmm.LEFT else scene) + ".gif"
    gif = f"naturalistic_gmm/{filename}"
    # The GMM protocol counts each hit once. Keep only public labels and GMM metadata.
    replay, _ = _build_replay_from_native(
        native, scene=scene, slot=MAPS[scene], title=title, ads_display=display,
        case_idx=index, paid_query=k, tilt_query=None, w_nat=1., gif_rel=gif,
    )
    replay.source = {
        "scene": title, "ads": display, "map": MAPS[scene], "seed": SEED,
        "case_index": index, "paid_query": k, "collision_time_s": trial["seconds"],
        "steering_flip_rate": trial["steering_flip_rate"], "frames": len(record["trace"]), "gif": gif,
    }
    replay.curves = curves
    replay.total_collisions = row["total_collisions"]
    replay.camera = _chase_path(replay, azimuth)
    return replay


def _chase_path(replay, azimuth):
    """Fit all three vehicle envelopes in the perspective frustum, smoothing only the camera."""
    actors = np.stack(list(replay.actors.values()), axis=1)
    center = actors[:, :, :2].mean(axis=1)
    yaw = gaussian_filter1d(np.unwrap(replay.actors["ego"][:, 2]), 2) + np.deg2rad(azimuth)
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    left = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    pitch = np.deg2rad(15)
    c, s = np.cos(pitch), np.sin(pitch)
    horizontal = np.tan(np.deg2rad(HORIZONTAL_FOV_DEG / 2))
    vertical = horizontal * REPLAY_FRAME_SIZE[1] / REPLAY_FRAME_SIZE[0]
    aim_z = 1.65
    distance = np.full(len(yaw), 10.5)
    # A camera at distance d sees (x, y, z) at depth d + x cos(pitch) - z sin(pitch).
    # Use the recorded yaw and dimensions at every tick, with room for the roof and wheels.
    for actor in replay.actors.values():
        direction = np.column_stack((np.cos(actor[:, 2]), np.sin(actor[:, 2])))
        along = direction * actor[:, 3:4] / 2
        across = np.column_stack((-direction[:, 1], direction[:, 0])) * actor[:, 4:5] / 2
        for corner in (along + across, along - across, -along + across, -along - across):
            offset = actor[:, :2] + corner - center
            x, y = (offset * forward).sum(axis=1), (offset * left).sum(axis=1)
            for z in (-aim_z, 1.8 - aim_z):
                required = np.maximum(abs(y) / horizontal, abs(x * s + z * c) / vertical) / .86
                distance = np.maximum(distance, required - x * c + z * s)
    distance = np.maximum(distance, gaussian_filter1d(distance, 2))
    aim = np.column_stack((center, np.full(len(yaw), aim_z)))
    eye = aim - distance[:, None] * np.column_stack((forward * c, np.full(len(yaw), -s)))
    return list(zip(eye.tolist(), aim.tolist(), strict=True))


def _render_gif(replay, frames: dict[int, np.ndarray], path: Path):
    """Use a constant metric BEV scale for the entire clip, including the approach."""
    meta = replay.source
    fig = plt.figure(figsize=(8, 3.1), dpi=150)
    front = fig.add_axes([.013, .114, .535, .777])
    plan = fig.add_axes([.56, .114, .427, .777])
    front.set(xticks=[], yticks=[])
    for spine in front.spines.values():
        spine.set_visible(False)
    image = front.imshow(frames[0], interpolation="antialiased")
    paint_map(plan, replay)
    positions = np.stack([a[:, :2] for a in replay.actors.values()], axis=1)
    centers = (positions.min(axis=1) + positions.max(axis=1)) / 2
    dx, dy = np.ptp(positions, axis=1).max(axis=0)
    aspect = plan.bbox.width / plan.bbox.height
    width = max(40., dx + 12., (dy + 12.) * aspect)
    centers[:, 1] -= .045 * width / aspect
    _scale_bar(plan, width)
    artists = add_vehicles(plan, replay)
    heading = f"{meta['scene']}  ·  {meta['map']}  ·  {meta['ads']}  ·  Case {meta['case_index']}  ·  Ours K = {meta['paid_query']}"
    fig.text(.013, .945, heading, fontsize=9.5, fontweight="bold", color=INK, va="center")
    clock = fig.text(.987, .945, "", ha="right", va="center", fontsize=9.5, fontweight="bold")
    fig.legend(handles=[Patch(facecolor=EGO, label="Ego ADS"), Patch(facecolor=TRAFFIC, label="Colliding vehicle"),
                        Patch(facecolor=OTHER, label="Background traffic")],
               loc="lower center", bbox_to_anchor=(.5, .003), ncol=3, frameon=False, fontsize=8)
    images = []
    try:
        for i, time in enumerate(replay.times):
            image.set_data(frames[i])
            _plot_view(plan, centers[i], width)
            update_vehicles(replay, i, artists)
            tag = "Collision   ·   " if i == replay.collision else ""
            clock.set_text(f"{tag}t = {time:.1f} s")
            clock.set_color(EGO if tag else INK)
            fig.canvas.draw()
            images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    finally:
        plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_gif(images, replay.times, path)


def main():
    from experiments.plotting.manuscript.naturalistic_sim import (
        render_naturalistic_simulator_figure,
    )

    apply_ieee_style()
    report = load_result("naturalistic_gmm_benchmark.json.gz")
    replays = {scene: _load_case(scene, report) for scene in gmm.SCENES}
    catalog = {
        "platform": "MetaDrive 3D", "seed": SEED, "method": "Ours", "prefix": PREFIX,
        "total_task_gifs": len(replays), "tasks": [r.source for r in replays.values()],
    }
    check_forbidden_text(catalog, "naturalistic_gmm_replay_catalog")
    batches = defaultdict(list)
    for scene, replay in replays.items():
        batches[MAPS[scene]].append((scene, replay, list(range(len(replay.times)))))
    plate = (gmm.CUT, gmm.MERGE, gmm.SCP, gmm.ROUND)
    contacts = {}
    for topology, jobs in batches.items():
        print(f"Opening {topology} for {len(jobs)} zero-step replays", flush=True)
        batch = _capture_map_batch(topology, jobs, camera_pose=lambda r, i: r.camera[i])
        for scene, replay, _ in jobs:
            frames = batch.pop(scene)
            path = GIF_DIR / replay.source["gif"]
            _render_gif(replay, frames, path)
            if scene in plate:
                contacts[scene] = frames[replay.collision]
            print(f"[OK] {path.name} ({len(frames)} frames, {path.stat().st_size:,} bytes)", flush=True)
            del frames
    path, audit = render_naturalistic_simulator_figure([(replays[s], contacts[s]) for s in plate], PREFIX)
    print(f"[OK] {path.name} {audit}", flush=True)
    write_json(AUDITS_DIR / "naturalistic_gmm_replay_catalog.json", catalog)


if __name__ == "__main__":
    main()
