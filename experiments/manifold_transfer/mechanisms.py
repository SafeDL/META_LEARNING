"""Evaluator-only plots data. No selection callback receives this module's outputs."""

from collections import defaultdict

import numpy as np
from scipy.special import softmax

from experiments.low_rate import ramp_models
from experiments.resume import paid_feedback_hash
from experiments.storage import read_json

from .banks import regression
from .folds import BANKS, OUT
from .ledger import costs, diagnostics
from .regression_arms import ARMS, CACHE, run
from .statistics import endpoints
from .study_replay import path_for
from .study_report import groups


def receipt(row, arm):
    if arm == "manifold":
        path = (
            OUT
            / "paid"
            / row["library"]
            / row["scene"]
            / row["ads"]
            / row["version"]
            / str(row["seed"])
            / "result.json.gz"
        )
    elif row["library"] == "regression":
        path = CACHE / row["scene"] / row["ads"] / row["version"] / str(row["seed"]) / (arm + ".json.gz")
    else:
        path = path_for("ablations", row, row["seed"], arm)
    data = read_json(path)
    assert data["new_physical_calls"] == 0 and data["specification"]["digest"] == row["digest"]
    assert paid_feedback_hash(data["query_ledger"]) == data["paid_feedback_hash"]
    if arm in row.get("paid_feedback_hash", {}):
        assert row["paid_feedback_hash"][arm] == data["paid_feedback_hash"]
    return data


def suite():
    refs = {
        (r["scene"], r["ads"], r["version"]): r
        for r in read_json(OUT / "evaluation.json.gz")["rows"]
        if r["library"] == "regression"
    }
    rows, paths = [], {}
    for task in regression():
        key = task["scene"], task["ads"], task["version"]
        ref = refs[key]
        spec = {k: v for k, v in ref.items() if k not in ("methods", "diagnostic", "error", "support")}
        row = dict(
            spec,
            methods={"manifold": ref["methods"]["manifold"]},
            paid_feedback_hash={},
            weights={},
            error=ref["error"],
            new_physical_calls=0,
        )
        y = task["labels"]
        new = y & ~np.array(task["previous"], dtype=bool)
        traces = {}
        for arm in ("manifold", *ARMS):
            data = receipt(row, arm)
            result = data["result"]
            idx = result["selected_indices"]
            metrics, err = endpoints(idx, y, None, task["previous"])
            if arm != "manifold":
                # Existing cache only, including independent frozen gate/score verification.
                _, _, checked = run(task, arm, spec)
                row["paid_feedback_hash"][arm] = data["paid_feedback_hash"]
                row["error"] = max(row["error"], checked, err)
                row["methods"][arm] = dict(metrics, **costs(result, task["durations"])[0])
            else:
                assert all(ref["methods"][arm][k] == v for k, v in metrics.items())
            w = diagnostics(result, row["initial"])["weights"]
            row["weights"][arm] = w
            traces[arm] = dict(
                index=idx,
                hits=y[idx].cumsum().tolist(),
                new=new[idx].cumsum().tolist(),
                weights=w,
                new_queries=(np.flatnonzero(new[idx]) + 1).tolist(),
                new_cases=[task["cases"][i].scenario_id for i in idx if new[i]],
            )
        paths["/".join(key)] = traces
        rows.append(row)
    assert len(rows) == 18
    return rows, paths


def component_ll(qs):
    p = np.asarray([q["component_p"] for q in qs])
    y = np.array([q["feedback"]["collision"] for q in qs])
    return np.log(np.where(y[:, None], p, 1 - p))


def shifts(row, names):
    baseline = receipt(row, "manifold")["result"]["queries"]
    ref = component_ll(baseline)[:, :-2].mean(0)
    good, bad = int(ref.argmax()), int(ref.argmin())
    out = dict(source_names=names, reference_ll=ref.tolist(), best=names[good], worst=names[bad])
    for arm in ("online_rss_gate", "online_rank_rss"):
        qs = receipt(row, arm)["result"]["queries"]
        ll = component_ll(qs)
        aux = 0.1 * np.array([q["rss_ll"] for q in qs])
        w = np.array([q["weights"] for q in qs])
        prior = w[0]
        eta = 4 / min(200, len(qs))
        after = (1 - eta) * softmax(np.log(w) + ll + aux, axis=1) + eta * prior
        binary = (1 - eta) * softmax(np.log(w) + ll, axis=1) + eta * prior
        out[arm] = dict(
            index=[q["index"] for q in qs],
            binary_gap=(ll[:, bad] - ll[:, good]).tolist(),
            rss_gap=(aux[:, bad] - aux[:, good]).tolist(),
            best_weight=after[:, good].tolist(),
            worst_weight=after[:, bad].tolist(),
            extra_worst_weight=(after[:, bad] - binary[:, bad]).tolist(),
        )
    return out


def physical(rows):
    from .folds import histories

    profiles = {}
    for scene in ("cut_in_onset", "car_following_braking_onset", BANKS[1].name, BANKS[2].name):
        a = not scene.startswith("two_vehicle")
        ads = ("target_linear_mpc", "target_ppo") if a else ("cbf_qp", "ccppo_round", "md_ppo_hist")
        subset = [r for r in rows if r["scene"] == scene and r["ads"] in ads]
        names = [h.source_id for h in histories(scene)[0]]
        if a:
            bank = {
                r["ads"]: read_json(OUT / "measurements" / (r["digest"] + ".json.gz"))
                for r in subset
                if r["seed"] == 11
            }
        else:
            root = next(p for p in BANKS if p.name == scene)
            bank = ramp_models.checked_split(root, "target", read_json(root / "registration.json"))
        levels = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]
        edges = np.histogram_bin_edges([r["rss"] for name in ads for r in bank[name]], bins=80)
        profile = dict(edges=edges.tolist(), quantiles=levels, controllers={})
        for name in ads:
            rss = np.array([r["rss"] for r in bank[name]])
            y = np.array([r["collision"] for r in bank[name]], dtype=bool)
            densities = {}
            for k, mask in (("collision", y), ("safe", ~y)):
                counts = np.histogram(rss[mask], bins=edges)[0]
                densities[k] = dict(
                    counts=counts.tolist(),
                    density=((counts / (counts.sum() * np.diff(edges))).tolist() if counts.sum() else None),
                )
            runs = {str(r["seed"]): shifts(r, names) for r in subset if r["ads"] == name}
            assert len(runs) == 5
            profile["controllers"][name] = dict(
                rss=rss.tolist(),
                collision=y.tolist(),
                quantile_values=np.quantile(rss, levels).tolist(),
                collision_rate=float(y.mean()),
                distribution=densities,
                gate=runs,
            )
        profiles[scene] = profile
    return profiles


def information(rows):
    bins = defaultdict(list)
    for row in rows:
        k = row["methods"]["manifold"]["total"]
        table = {}
        for arm in ("manifold", "no_offline_rss"):
            qs = receipt(row, arm)["result"]["queries"][:60]
            p = np.array([q["probability"] for q in qs])
            y = np.array([q["feedback"]["collision"] for q in qs])
            table[arm] = dict(
                nll=-np.log(np.where(y, p, 1 - p).clip(1e-15)),
                brier=(p - y) ** 2,
                hits=y.cumsum(),
                holdout_nll=row["methods"][arm]["nll"],
                holdout_brier=row["methods"][arm]["brier"],
            )
        bins["M≤50" if k <= 50 else "51≤M≤100" if k <= 100 else "101≤M<200"].append(table)
    out = {}
    for name, items in bins.items():
        means = {
            arm: {k: np.mean([t[arm][k] for t in items], axis=0).tolist() for k in data}
            for arm, data in items[0].items()
        }
        delta = np.subtract(means["no_offline_rss"]["nll"], means["manifold"]["nll"])
        out[name] = dict(
            pairs=len(items),
            curves=means,
            gain_nats=delta.tolist(),
            cumulative_gain_nats=delta.cumsum().tolist(),
        )
    return out


def diagnostics_data(rows, suites):
    layers = groups(rows)
    weights = {}
    for name, subset in layers.items():
        n = min(len(r["weights"][arm]) for r in subset for arm in ("manifold", "flat_uniform"))
        weights[name] = {
            a: np.mean([r["weights"][a][:n] for r in subset], axis=0).tolist()
            for a in ("manifold", "flat_uniform")
        }
    return dict(
        new_physical_calls=0,
        weights=weights,
        regression=suites,
        low_rate=information(layers["低碰撞率合并"]),
        rss=physical(rows),
        definitions=dict(
            weights="查询前历史总权重、shared_target、raw_target，取共同长度",
            source="仅作事后诊断。按同种子冻结轨迹平均二值对数似然定义最佳与最差历史源",
            gap="最差减最佳。rss_gap 已乘 0.1，extra_worst_weight 是同一步有无 RSS 项的更新后差",
            information="纯碰撞离线减联合离线的逐步对数损失。前20次同点，之后为各自策略路径，非费舍尔信息",
        ),
    )
