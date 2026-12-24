"""Public admission tables and independent native bank checks."""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from experiments.manifold_transfer.reports import report_path
from experiments.parallel import initialize_worker, prepare_processes
from experiments.storage import read_json, sha256_file, write_json

from .symmetric_benchmark import (
    AUDIT,
    CANDIDATES,
    FROZEN,
    HISTORY,
    LEVELS,
    OBS,
    REG,
    ROOT,
    SCENES,
    SEEDS,
    A,
    B,
    disjoint,
    effective_registration,
    first,
    identity,
    old_keys,
)
from .symmetric_benchmark_admission import decision, names, rectangle

MD = report_path("standard_benchmark")
JSON = ROOT.parent / "standard_benchmark.json.gz"
FORBIDDEN = ("target_", "md_", "_hist", "_round", "_inter", "HRT-JF")
COORDS = re.compile(r'(?i)\b(?:coordinates?|coords?|selected_indices|scenario_id|queries|initial_indices)\b')
DISPLAY = {
    "target_idm_mobil": "IDM-MOBIL", "target_fvdm_lane": "FVDM-Lane",
    "target_linear_mpc": "Linear-MPC", "target_nonlinear_trajectory": "Nonlinear-MPC",
    "target_uct": "UCT", "target_beam": "Beam-Search", "target_ppo": "PPO",
    "target_dqn": "DQN", "continuous_sac": "SAC", "online_mc_ppo": "MC-PPO",
    "social_attention_ddqn": "Social-DDQN", "cbf_qp": "CBF-QP", "frenet_lattice": "Frenet-Lattice",
    "md_idm_policy": "IDM-MD", "route_beam": "Route-Beam", "route_nl_mpc": "Route-NL-MPC",
    "route_uct": "Route-UCT", "md_ppo_hist": "PPO-MD", "coptidice": "COptiDICE",
    "di_drive_macro_dqn": "Macro-DQN", "ccppo_round": "CCPPO", "cl_inter": "CL-PPO",
    "route_idm_mobil": "Route-IDM-MOBIL", "route_fvdm_lane": "Route-FVDM",
    "md_ppo_expert": "PPO-Expert", "copo_inter": "CoPO", "ippo_inter": "IPPO",
}
GROUP = dict(rule="规则", optimization="优化", search="搜索", learning="学习", planning="规划与规则")
LEVEL = dict(zip(LEVELS, ("宽", "中", "紧")))


def label(lib, a, source=False):
    if a.startswith("history_"):
        a = a.replace("history_", "target_").removesuffix("_native")
    name = "Route-MPC" if lib == "B" and a == "target_linear_mpc" else DISPLAY[a]
    return name + (" (Hist)" if source else "")


def ego_routes():
    from . import platform_b_expand as platform
    platform.runtime()
    from metadrive import MetaDriveEnv

    from experiments.collection.metadrive.gate_zero import SEED as map_seed
    from experiments.collection.metadrive.gate_zero import road_config
    from experiments.collection.metadrive.scenes import HORIZON, conflict_routes
    from experiments.low_rate.route_checks import CROSS, LEFT, routes
    paths = {}
    for scene, topology in zip(B, ("SrS", "SX", "SX", "O"), strict=True):
        config = road_config(topology, HORIZON)
        config["random_spawn_lane_index"] = False
        env = MetaDriveEnv(config)
        try:
            env.reset(seed=map_seed)
            if scene in B[1:3]:
                paths[scene, 0] = routes(env, CROSS if scene == B[1] else LEFT)[0][0]
            else:
                for variant in range(3 if scene == B[0] else 2):
                    kind = "ramp_merge" if scene == B[0] else "roundabout_yield"
                    paths[scene, variant] = conflict_routes(env, kind, variant).ego
        finally:
            env.close()
    return paths


def verify_group(path, scene, stage, a, rows, coords, reg_id, routes):
    from experiments.collection.metadrive.audit_feedback import recompute
    from experiments.rss import frame_margin
    errors = [0.]
    for i, (r, row) in enumerate(zip(rows, coords, strict=True)):
        f = path / f"{i:06d}.json.gz"
        assert sha256_file(f) == r["sha256"]
        v = read_json(f)
        assert v["row"] == row and v["ads"] == a and v["registration"] == reg_id
        assert all(r[key] == v[key] for key in r if key not in ("quality", "sha256"))
        if scene in B:
            assert v["collision"] == any(h for _, h, _ in v["contacts"])
            assert v["background_contact"] == any(g for _, _, g in v["contacts"])
        else:
            assert v["collision"] == any(frame["collision"] for frame in v["trace"])
        if stage == "empty":
            assert v["rss"] is None and not v["collision"]
            continue
        if scene in B:
            assert v["rss"] == min(v["margins"].values())
            for k, margin in v["margins"].items():
                value = recompute([[g["ego"], g[k]] for g in v["trace"]], routes[scene, row[0]])
                errors.append(first.margins_error(margin, value))
        else:
            value = min(frame_margin(g)["margin"] for g in v["trace"])
            errors.append(first.margins_error(v["rss"], value))
    return max(errors)


def check_panel(scene, plan, mode, stage, table, reg_id, pool, routes):
    path = ROOT / mode / stage / scene
    records = read_json(path / "panel.json.gz")
    errors = [0.]
    jobs = []
    count = 0
    for k, group in table.items():
        assert set(records[k]) == {a for a, r in group.items() if r["stage"] == stage}
        for a, rows in records[k].items():
            item = group[a]
            assert item["mask"] == [i for i, r in enumerate(rows) if r["collision"]]
            assert item["hits"] == len(item["mask"])
            assert item["background"] == sum(r["background_contact"] for r in rows)
            if stage == "empty":
                assert item["early"] == sum(r["offroad"] for r in rows)
                assert item["empty_ok"] == (item["early"] == 0)
            coords = plan[k]["screen"][:9] if stage == "empty" else plan[k][stage]
            assert len(coords) == len(rows) == item["n"]
            count += len(rows)
            errors.extend(r["error"] for r in rows)
            if pool:
                if mode == "single":
                    coords = [r[:5] for r in coords]
                jobs.append(pool.submit(verify_group, path/k/a, scene, stage, a, rows, coords, reg_id, routes))
    errors.extend(job.result() for job in jobs)
    assert 0 <= max(errors) < 1e-12
    return count, max(errors)


def verify_banks(pool=None, routes=None):
    from .evaluate import frozen
    reg, audit, prior = effective_registration(), read_json(AUDIT), read_json(first.REG)
    assert reg["geometry"] == audit["geometry"]
    assert frozen()[0] == reg["frozen"] == FROZEN
    assert audit["registration"] == sha256_file(REG)
    assert reg["original_stop"] == sha256_file(first.AUDIT)
    assert reg["original_protocol"] == sha256_file(first.REG)
    assert reg["observations"] == prior["observations"] == sha256_file(OBS)
    assert audit["method_scores_read"] == 0
    errors = [audit["max_error"]]
    for lib, scenes in SCENES.items():
        assert decision(lib, audit) == audit["decisions"][lib]
        chosen = audit["decisions"][lib]["selected"]
        if chosen:
            assert rectangle(lib, chosen["sources"], chosen["targets"],
                             list(product(names(chosen["targets"]), scenes))) == chosen["cells"]
        for scene in scenes:
            plans = reg["designs"][scene]["levels"]
            old = old_keys(scene, prior)
            rows = [identity(scene, row) for p in plans.values()
                    for part in ("screen", "history", "evaluation") for row in p[part]]
            assert disjoint(old, rows) == len(old)+5250 and None not in rows
            for key in ("empty", "screen", "single", "history", "evaluation"):
                if key == "single" and scene not in audit.get(key, {}):
                    continue
                formal = key in ("history", "evaluation")
                if formal and not chosen:
                    assert scene not in audit[key]
                    continue
                table = audit[key][scene]
                one = key == "single" or (formal and scene == B[-1] and chosen["single"])
                if formal:
                    level = chosen["levels"][scene]
                    assert list(table) == [level]
                    assert set(table[level]) == set(names(chosen["sources" if key == "history" else "targets"]))
                count, err = check_panel(scene, plans, "single" if one else "native",
                                         "screen" if key == "single" else key,
                                         table, audit["registration"], pool, routes)
                assert count == audit["calls"][key][scene]
                errors.append(err)
                print(scene, key, count, err, flush=True)
    return reg, audit, max(errors)


def audit_native():
    prepare_processes()
    initialize_worker()
    routes = ego_routes()
    with ProcessPoolExecutor(12, initializer=initialize_worker) as pool:
        reg, audit, peak = verify_banks(pool, routes)
    write_json(ROOT / "verification.json", dict(
        admission=sha256_file(AUDIT), registration=sha256_file(REG), geometry=reg["geometry"],
        max_error=peak, checked=sum(sum(g.values()) for g in audit["calls"].values()),
        new_physical_calls=0, calibration=FROZEN))


def panels(lines, audit):
    output = {}
    for lib, scenes in SCENES.items():
        state = audit["decisions"][lib]
        chosen = state["selected"]
        summary = output[lib] = dict(attempts=state["counts"], cells=0, screen={})
        lines.extend(["", f"## 平台 {lib} 准入", ""])
        for trial in state["counts"]:
            h, t = trial["size"]
            if lib == "B":
                h, t = 2*h, 2*t
            route = "，环岛单车" if trial["single"] else ("，环岛双车" if lib == "B" else "")
            lines.append(f"- {h} 源与 {t} 目标{route}，可行档位与名册组合 {trial['feasible']} 个。")
        if chosen:
            summary.update(cells=chosen["cells"], levels=chosen["levels"], single=chosen["single"])
            lines.extend(["", f"通过 {chosen['cells']} 项完整任务。所选档位为" +
                          "、".join(s+LEVEL[k]+"档" for s, k in chosen["levels"].items()) + "。"])
            for key, title in (("sources", "历史源"), ("targets", "目标 ADS")):
                summary[key] = {GROUP[g]: [label(lib, a, key == "sources") for a in ids]
                                for g, ids in chosen[key].items()}
                lines.append(title+"包括"+"、".join(names(summary[key]))+"。")
        else:
            lines.extend(["", "主矩形和预登记备用矩形均无解。该平台停止，未采集正式库。"])
        lines.extend(["", "表中按宽、中、紧列出每 150 例碰撞数。带 (Hist) 的行为历史源。"
                      "“空”后数字为 9 次空路中的提前驶离数，该格未进行有车盲筛。"
                      "括号内为出现背景互撞的例数。兼任候选只执行一次，每个组合仅能承担一个角色。", ""])
        headings = list(scenes)
        if lib == "B" and audit.get("single"):
            headings.append("单车环岛")
        lines.extend(["|候选|"+"|".join(headings)+"|", "|---|"+"---:|"*len(headings)])
        for source, roster in ((True, HISTORY), (False, CANDIDATES)):
            for a in names(roster[lib]):
                title = label(lib, a, source)
                cells = []
                summary["screen"][title] = {}
                for scene in headings:
                    levels = audit["single"][B[-1]] if scene == "单车环岛" else audit["screen"][scene]
                    values = [levels[k][a] for k in LEVELS]
                    summary["screen"][title][scene] = [
                        dict(early=r["early"], hits=r["hits"] if r["stage"] == "screen" else None,
                             background=r["background"]) for r in values]
                    cells.append("/".join("空"+str(r["early"]) if r["early"] else str(r["hits"]) +
                                          (f"({r['background']})" if r["background"] else "") for r in values))
                lines.append("|"+title+"|"+"|".join(cells)+"|")
        if lib == "A":
            masks = [len({tuple(audit["screen"]["LVD"][k][a]["mask"]) for a in names(HISTORY[lib])})
                     for k in LEVELS]
            summary["lvd_distinct"] = masks
            lines.extend(["", "LVD 八源的不同碰撞集合数依次为 "+" / ".join(map(str, masks))+"。"])
        if chosen:
            lines.extend(["", "### 正式库原生碰撞数", "", "|ADS|"+"|".join(scenes)+"|",
                          "|---|"+"---:|"*len(scenes)])
            summary["native"] = {}
            for stage, key in (("history", "sources"), ("evaluation", "targets")):
                for a in names(chosen[key]):
                    name = label(lib, a, stage == "history")
                    native = {s: audit[stage][s][chosen["levels"][s]][a] for s in scenes}
                    summary["native"][name] = {s: {k: r[k] for k in ("hits", "n", "background")}
                                               for s, r in native.items()}
                    lines.append("|"+name+"|"+"|".join(str(r["hits"]) for r in native.values())+"|")
    return output


def publish(lines, report):
    body = "\n".join(lines)+"\n"
    data = json.dumps(report, ensure_ascii=False, allow_nan=False)
    for text in (body, data):
        assert not COORDS.search(text)
        assert not any(word in text for word in FORBIDDEN)
    assert report["max_error"] < 1e-12 and report["new_physical_calls"] == 0
    MD.write_text(body, encoding="utf-8")
    write_json(JSON, report)
    assert read_json(JSON) == report and MD.read_text(encoding="utf-8") == body

def separation(reg):
    """Check the realized draw against the pilot, confirmation, reserve and published pools."""
    from experiments.low_rate.confirmation_design import junction_key
    from experiments.low_rate.design import MD as ramp
    from experiments.low_rate.design import native_key
    from experiments.low_rate.route_checks import CROSS, LEFT
    low = Path("results/low_rate")
    prior = read_json(first.REG)
    result = {}
    for scene, entry in reg["designs"].items():
        old = old_keys(scene, prior)
        assert len(old) == entry["old_count"]
        if scene in A:
            for root in ("k_shot_adaptation", "public_ads"):
                base = Path("results") / root / "physical"
                for manifest in base.glob(f"*/{first.KINDS[scene]}/*/manifest.json"):
                    for c in read_json(manifest)["scenarios"]:
                        old.add(identity(scene, [c["categories"].get("side"),
                                                 *(c["parameters"][k] for k in first.FIELDS[scene])]))
        if scene == B[0]:
            banks = read_json(low/"registration.json")["banks"]
            designs = read_json(low/"screen/stratified_ramp/registration.json")["design"]
            for levels in [banks[ramp], banks["ramp_with_leading_passer"], *designs.values()]:
                for tier in levels.values():
                    old.update(native_key(ramp, r) for r in tier["coordinates"])
            for p in (low/"qualification/metadrive").glob("**/registration.json"):
                for row in read_json(p).get("rows", []):
                    if len(row) == 7:
                        old.add(native_key(ramp, row))
            for p in (low/"qualification/planners/metadrive").glob("*/*.json.gz"):
                row = read_json(p).get("coordinate")
                if row and len(row) == 7:
                    old.add(native_key(ramp, row))
        if scene in B[1:3]:
            kind = CROSS if scene == B[1] else LEFT
            conf = low / "confirmation"
            groups = [v for k, v in read_json(conf/"registration.json")["design"].items()
                      if k.startswith(kind)]
            for p in (conf/"replacements").glob("*/registration.json"):
                info = read_json(p)
                if info["slot"] == kind:
                    groups.append(info["design"])
            for levels in groups:
                for tier in levels.values():
                    for row in tier["coordinates"]:
                        key = junction_key(kind, row, first.stations())
                        assert not isinstance(key, str)
                        old.add(key)
        pools = [[identity(scene, r) for plan in entry["levels"].values() for r in plan[part]]
                 for part in ("screen", "history", "evaluation")]
        assert None not in old and all(None not in group for group in pools)
        assert disjoint(old, *pools) == len(old)+5250
        if scene == B[-1]:
            assert disjoint([k[:5] for k in old], *[[k[:5] for k in group] for group in pools]) == len(old)+5250
        result[scene] = dict(previous=len(old), screening=450, history=1800, evaluation=3000,
                             shared_with_previous=0, shared_across_splits=0)
    return result


def collision_partners(scene, level, ads, audit):
    from collections import Counter
    summary = Counter()
    for a in ads:
        rows = audit["screen"][scene][level][a]
        for i in rows["mask"]:
            data = read_json(ROOT / "native/screen" / scene / level / a / f"{i:06d}.json.gz")
            if scene in A:
                actor = data["contacts"]["ego"]
                partner = {"guard_rear": "相邻车道后车", "obstacle": "障碍物",
                           "lead": "前车", "guard_front": "相邻车道前车"}[actor]
            else:
                roles = next(roles for _, roles, _ in data["contacts"] if roles)
                partner = "+".join(sorted(roles))
            summary[partner] += 1
    return dict(summary)



def natural_table(lines, reg):
    from .naturalistic_exposure import ess
    lines.extend(["", "## 自然驾驶密度与外推范围", "",
                  "沿用初版四个数据集的封存观测数组。录像分为训练、验证、留出三组。"
                  "在训练组拟合 1、4、8 分量高斯混合，按验证对数似然选择，再用前两组重拟合。"
                  "支撑为每个观测维度均落在前两组 0.5% 至 99.5% 分位区间内的比例。"
                  "有限池密度归一化后混入 5% 均匀质量。每档按 1,000 个公开设计点计算，没有使用目标响应。",
                  "", "|场景|数据集|录像划分|各因子样本划分|暴露字段|", "|---|---|---|---|---|"])
    mapping = {
        "Merging": "主车距离、主车速度、合流速度、到达时差 × 后车距离、相对增速",
        "SCP": "主车距离与速度、第一车速度与时差 × 第二车速度与时差",
        "LTAP-OD": "主车距离与速度、对向车速度与时差 × 横穿车速度与时差（借用 SCP 边际）",
        "Roundabout": "主车距离与速度、循环首车速度与时差 × 循环后车速度与时差",
        "LVD": "自车速度、闭合速度、初始间距、前车减速度",
        "Cut-In": "自车速度、闭合速度、初始间距、切入时长",
        "Cut-Out": "自车速度、后车间距、切出时长 × 独立均匀障碍距离",
    }
    data, table = {}, []
    with np.load(OBS) as archive:
        arrays = {key: archive[key] for key in archive}
    for scene, entry in reg["designs"].items():
        output = read_json(ROOT / "natural" / (scene+".json.gz"))
        assert output["registration"] == sha256_file(REG)
        if scene == B[-1]:
            assert output["geometry"] == reg["geometry"]
        dataset = entry["data"]
        groups = reg["recordings"][dataset]
        assert disjoint(*groups) == {"highD": 60, "exiD": 93, "inD": 33, "rounD": 24}[dataset]
        observed = []
        for array, _ in first.factors(scene, arrays):
            split = [sorted(set(array[array[:, 1] == j, 0].astype(int).tolist())) for j in range(3)]
            assert all(set(ids) <= set(allowed) for ids, allowed in zip(split, groups, strict=True))
            disjoint(*split)
            observed.append(split)
        sizes = "/".join(str(len(g)) for g in groups)
        if observed[0] != groups:
            sizes += "（有效 " + "/".join(str(len(g)) for g in observed[0]) + "）"
        stats = output["levels"]
        samples = [fit["samples"] for fit in stats["wide"]["factors"]]
        split = " × ".join("/".join(map(str, n)) for n in samples)
        lines.append(f"|{scene}|{dataset}|{sizes}|{split}|{mapping[scene]}|")
        levels = {}
        for k in LEVELS:
            r = stats[k]
            w = np.asarray(r["weights"])
            assert len(w) == 1000 and abs(w.sum()-1) < 1e-12 and abs(ess(w)-r["ess"]) < 1e-12
            assert r["ess"] > 0 and np.isfinite(w).all()
            assert all(f["recordings"] == list(map(len, split))
                       for f, split in zip(r["factors"], observed, strict=True))
            u = r["uniform_obstacle_density"]
            if scene == "Cut-Out":
                assert u == 1/np.ptp(entry["levels"][k]["bounds"][2])
            ll = r["test_ll"]
            quant = "/".join(f"{v*1000:.3f}" for v in r["quantiles"])
            table.append(f"|{scene} {LEVEL[k]}|{ll:.4f}|{r['overlap']:.1%}|{r['ess']:.2f}|"
                         f"{r['fraction']:.2%}|{quant}|{r['max_share']:.3%}|")
            levels[k] = {key: value for key, value in r.items() if key not in ("weights", "factors")}
            levels[k]["components"] = [f["components"] for f in r["factors"]]
        data[scene] = dict(dataset=dataset, recordings=groups, observed=observed, samples=samples,
                           fields=entry["fields"], mapping=mapping[scene], levels=levels)
    lines.extend(["", "× 表示按因子相乘。到达时差来自运动学投影，重复使用同一录像因子的行数不能相加。"
                  "留出 LL 是各观测因子留出集的平均对数密度之和。Cut-Out 的障碍距离没有自然观测，"
                  "宽、中、紧档均匀密度分别为 1/120、1/110、1/100 m⁻¹，未计入观测 LL。"
                  "权重分位数按 5%、50%、95%、99% 排列，以千分之一为单位。", "",
                  "|场景与档位|留出 LL|支撑重叠|ESS|ESS/N|权重分位数（‰）|最大占比|",
                  "|---|---:|---:|---:|---:|---:|---:|", *table, "",
                  "平台 B 的边际支撑较高，仍无法保证多车联合行为的真实性。平台 A 未达到期望的高支撑。"
                  "LVD 紧档仅 3.6% 落入上述边际区间，Cut-Out 留出组仅 17 条观测。"
                  "有效样本量描述权重集中程度，不能消除超出观测范围的外推。"])
    return data


def diagnostics(lines, audit):
    from .symmetric_benchmark import SIZES
    from .symmetric_benchmark_admission import options, rosters
    results = {}
    lines.extend(["", "## 哪些环节阻断了共同名册", "",
                  "下表按档位计算目标候选平均碰撞率。平台 B 统一使用四场景、三档空路全通的 10 个目标，"
                  "平台 A 使用 11 个目标。该描述性均值只用于检查域梯度，准入始终逐项判断。"
                  "单场景可行数计入档位和名册选择，按各平台上文的规格顺序列出。", "",
                  "|场景|宽|中|紧|单场景可行数|", "|---|---:|---:|---:|---:|"])
    for lib, scenes in SCENES.items():
        common = [a for a in names(CANDIDATES[lib])
                  if all(audit["empty"][s][k][a]["empty_ok"] for s in scenes for k in LEVELS)]
        for scene in scenes:
            tab = audit["screen"][scene]
            rates = [sum(tab[k][a]["hits"] for a in common)/(150*len(common)) for k in LEVELS]
            feasible = [len(list(options(lib, {scene: tab}, size))) for size in SIZES[lib]]
            results[scene] = dict(rates=rates, feasible=feasible, common=len(common))
            lines.append("|"+scene+"|"+"|".join(f"{x:.2%}" for x in rates)+"|"+
                         "/".join(map(str, feasible))+"|")
        attempts = []
        for size in SIZES[lib]:
            n = sum(not set(names(h)).intersection(names(t)) for h in rosters(lib, size[0], True)
                    for t in rosters(lib, size[1], False))
            attempts.append(n*len(LEVELS)**len(scenes))
        results[lib] = dict(search_space=attempts)
    for k in LEVELS:
        masks = [set(audit["screen"]["LVD"][k][a]["mask"]) for a in names(HISTORY["A"])]
        results["LVD"][k] = dict(union=len(set.union(*masks)), shared=len(set.intersection(*masks)))
        for scene, lib in (("SCP", "B"), ("Cut-Out", "A")):
            group = CANDIDATES[lib]["learning"]
            counts = collision_partners(scene, k, group, audit)
            assert sum(counts.values()) == sum(audit["screen"][scene][k][a]["hits"] for a in group)
            results[scene][k] = counts
    lines.extend(["",
        "**平台 B。** Merging 的 IPPO 三档均为零碰。即使每类只保留两源和两目标，"
        "SCP 的学习目标仍只有 COptiDICE 在宽、中档通过，紧档无人通过。"
        "LTAP-OD 的规划目标最多两套通过。环岛双车宽档有 20 个主规格组合，"
        "中档 Route-MPC 有一例背景车互撞，剔除该格。单车回退条件未触发。",
        "", "**平台 A。** LVD 的八源共同碰撞数为 0/1/8，至少一源碰撞数为 1/3/14。"
        "紧档七源碰撞集合一致，FVDM-Lane 多撞 6 例。集合多样性通过，但仍存在明显集中。"
        "Cut-In 的 Beam-Search 为 7/17/29，宽、中档的学习目标均可取 PPO 和 MC-PPO。"
        "Cut-Out 中档的规则、优化、搜索均可各选两套，五个学习目标三档均超上限。"
        "去掉搜索仍不能补足学习目标。",
        "", "### 阻断场景的碰撞对象", "",
        "下表汇总五个学习目标，每一档共 750 次执行。SCP 取首次主车接触，Cut-Out 使用原生主车碰撞伙伴。"
        "不同目标共用测试用例，这些次数不能视作独立样本。", "",
        "|场景|对象|宽|中|紧|合计|","|---|---|---:|---:|---:|---:|"])
    for scene in ("SCP", "Cut-Out"):
        for key in sorted(results[scene]["wide"]):
            title = {"left_crosser": "左侧横穿车", "right_crosser": "右侧横穿车"}.get(key, key)
            values = [results[scene][k].get(key, 0) for k in LEVELS]
            lines.append(f"|{scene}|{title}|"+"|".join(map(str, values))+f"|{sum(values)}|")
    return results



def stop_report():
    from .symmetric_benchmark_geometry import GEOMETRY
    reg, audit, error = verify_banks()
    verification = read_json(ROOT / "verification.json")
    assert verification["admission"] == sha256_file(AUDIT)
    assert verification["geometry"] == sha256_file(GEOMETRY)
    assert verification["registration"] == sha256_file(REG)
    assert all(not s["selected"] and not s["retry"] for s in audit["decisions"].values())
    assert not audit["history"] and not audit["evaluation"]
    assert not any((ROOT.parent / "paid" / ROOT.name).rglob("*.json.gz"))
    assert not any((ROOT / "models").rglob("*"))
    changes = read_json(GEOMETRY)["changes"]
    totals = {k: sum(x["stage"] == k for x in changes) for k in ("screen", "history", "evaluation")}
    peak = max(error, verification["max_error"])
    assert verification["checked"] == sum(sum(group.values()) for group in audit["calls"].values())
    lines = [
        "# 双平台对称法规场景基准准入报告", "",
        "**两平台分别停止。** 平台 B 在 SCP 最多只有一个学习目标合格，平台 A 在 Cut-Out 没有学习目标合格。"
        "两种备用规格都要求至少两个学习目标。正式任务数为 0，无法判断任何方法的性能。", "",
        "|平台|空路执行|提前驶离|有车执行|背景互撞用例|主规格|备用规格|正式任务|",
        "|---|---:|---:|---:|---:|---|---|---:|",
        "|B · MetaDrive|1,836|2|30,450|1|6 × 4|4 × 4|0|",
        "|A · HighwayEnv|1,539|0|25,650|0|8 × 3|6 × 3|0|",
        "", "## 域修订及准入依据", "",
        "初版[停止裁决](../../manifold_transfer/standard_benchmark/admission_audit.json)完整保留，仓库路径为 "
        "`results/manifold_transfer/standard_benchmark/admission_audit.json`。"
        "初版 Cut-In 的最短换道时长为 2.32 秒且包含负闭合速度，Beam-Search 为 0/1/1 碰。"
        "LVD 最小间距约 4.31 米，八源分别在相同的 7/16/20 个用例上碰撞。"
        "本轮独立登记（本地 `symmetric_benchmark/registration.json`）和[盲筛审计](../../manifold_transfer/symmetric_benchmark/admission_audit.json)"
        "记录了新设计及两个平台各自的停止裁决。法规名称仅指功能场景对应关系，不构成认证结论。", "",
        "平台 B 先运行。采用 MetaDrive 0.4.3、Panda3D 1.10.13、NumPy 2.2.6。"
        "合流、横穿、左转、环岛分别使用 SrS、SX、SX、O。"
        "按宽、中、紧把时差与初始接近距离半宽缩放至 1.30、1.00、0.72 倍，"
        "冲突分层占比设为 7.5%、15.5%、27%，按各池规模取整。IPPO 取代空路不稳定的 SAC-MD。"
        "Route-Beam 是候补源或目标，同一组合不得兼任。", "",
        "双车环岛使用六个连续参数。第一次有车运行发现沿路间距不足以排除弯道上的初始车身重叠。"
        "在原登记拒绝无效几何原则下补做了原生第零帧检查（本地 `symmetric_benchmark/spawn_clearance.json.gz`）。"
        "保留原始抽样和已接受的用例，沿对应随机流补足同路线、同分层的宽档用例。"
        f"盲筛、历史、评价各替换 {totals['screen']}、{totals['history']}、{totals['evaluation']} 例。"
        "空路样本未变。未完成的初始重叠尝试及静态出生检查不计入完整执行数。", "",
        "平台 A 自车速度均为 20–34 m/s。LVD 的净间距下限为 12 m，上限为 65/55/48 m，"
        "非负闭合速度上限为 8/10/11 m/s，减速度范围为 1.5–5.5、2.0–6.2、2.5–7.0 m/s²。"
        "Cut-In 仅取正闭合速度，上限为 9/10/12 m/s，间距为 8–48、6–42、5–36 m，"
        "换道时长为 1–3、1–2.6、1–2.2 秒。Cut-Out 时长为 1–2.4 秒，后车间距为 12–65 m，"
        "障碍距离为 95–215、85–195、75–175 m。", "",
        "两平台分别对所有候选重做空路验收。每档先检查 9 例，通过后用同一批 150 例有车场景盲筛。"
        "每个入选格要求零背景互撞，历史源为 1–149 碰，目标为 3–33 碰。"
        "B 各范式内、A 的 LVD 八源及保留源中均须观察到至少两种碰撞集合。"
        "每个场景可独立取档，名册跨场景固定。没有读取方法分数或设置性能门槛。"
    ]
    platform = panels(lines, audit)
    results = diagnostics(lines, audit)
    natural = natural_table(lines, reg)
    old = separation(reg)
    lines.extend(["", "## 审计与结论边界", "",
        f"七场景共登记 36,750 个互斥设计点，与 {sum(v['previous'] for v in old.values()):,} 个同拓扑旧库及初版设计点"
        "的交集为 0。每场景每档的 600 个历史点和 1,000 个目标点仅完成设计。"
        f"[逐条核验](../../manifold_transfer/symmetric_benchmark/verification.json)共 {verification['checked']:,} 条完整执行，"
        f"检查文件摘要、登记、原生碰撞和有车轨迹 RSS，最大绝对误差 {peak:.6g}。", "",
        f"冻结校准 SHA-256 为 `{FROZEN}`。报告不含禁用术语或非有限数值。", "",
        "双停后未启动迁移模型训练、留出重训和付费回放。选例阶段新增物理调用 0。"
        "预算 180、种子 11/23/37/53/71、共同前缀 20 和短前缀 5 均未用于正式测试。"
        "可配对任务和完整 ADS 块均为 0，故未进行登记的 10,000 次整块重抽（种子 202）。"
        "付费账本误差、配对误差和右删失率均无观测值。", "",
        "|评测|停止后缺失的估计量|", "|---|---|",
        "|RQ1|AURC、Oracle 效率、两类召回、簇召回、Q50、Q90、删失、预测质量与共同时间窗|",
        "|短前缀|六臂冷启动比较|",
        "|RQ3|离线与在线 RSS、权重和采集策略消融|",
        "|RQ4|对称留出后错配差值，无法检验旧单源混杂的影响|",
        "|RQ5|加权曲线、加权召回、高暴露召回及冻结 β = 0.50 的收益和预测不变性|",
        "", "方法归属沿用项目规范。Huang-BO-RF、ATSLG 和 ScenarioFuzz 属于自动驾驶文献方法。"
        "HyperBO 和 RGPE-Mean 属于通用方法的领域移植。GP50、严格无历史、Standardized Pooled GP、"
        "静态先验和随机属于工程对照，机理变体属于消融。", "",
        "终审核对时应区分空路淘汰、背景互撞、零碰、目标过密和共同名册不足。"
        "如另行登记新域，优先分别检查 SCP 两向横穿时差与 Cut-Out 后车冲突。"
        "本次碰撞对象统计仅描述相关分布，无法识别单个物理参数的因果作用。"])
    report = dict(status="both_stopped", registration=sha256_file(REG), original_stop=reg["original_stop"],
                  admission=sha256_file(AUDIT), geometry=reg["geometry"], replacements=totals,
                  calibration=FROZEN, calls=audit["calls"], native_verified=verification["checked"],
                  method_scores_read=audit["method_scores_read"], new_physical_calls=0, nonfinite=0, max_error=peak,
                  empty_departures=sum(r["early"] for s in audit["empty"].values()
                                       for layer in s.values() for r in layer.values()),
                  background_contacts=audit["background_contacts"], versions=reg["versions"],
                  paid_error=None, paired_error=None, paired_blocks=0, tasks=0, censoring=None,
                  platform=platform, diagnostics=results, separation=old, natural=natural,
                  bootstrap=dict(**reg["bootstrap"], executed=0), seeds=SEEDS, budget=180,
                  evaluation={k: None for k in ("RQ1", "short_prefix", "RQ3", "RQ4", "RQ5")})
    publish(lines, report)


if __name__ == "__main__":
    import sys
    {"verify": audit_native, "report": stop_report}[sys.argv[1]]()

