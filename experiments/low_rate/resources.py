"""Resource inventory for completed native blocks, with equal-time sensitivity."""
from collections import defaultdict
from math import fsum
from pathlib import Path
import numpy as np

from experiments.storage import read_json,sha256_file,write_json
from .design import OUT
from .pilot_results import checked
from .matrix import GROUPS


def block(path):
    gate = read_json(path/("gate.json" if (path/"gate.json").exists() else "verification.json"))
    info = read_json(path/"resources.json")
    trials = read_json(path/"trials.json.gz")
    if (sha256_file(path/"trials.json.gz")!=gate["trials"] or sum(map(len,trials.values()))!=info["total"]
            or sum(r["size"] for cases in trials.values() for r in cases)!=info["bytes"]):
        raise ValueError("Unverified block")
    launches = [read_json(p) for p in sorted(path.glob("run_*.json"))]
    elapsed = fsum(r["wall_s"] for r in launches)
    return dict(**info,trials=gate["trials"],launches=launches,elapsed_s=elapsed,
                per_trace_bytes=info["bytes"]/info["total"],throughput=info["total"]/elapsed if elapsed else None,
                passed=gate.get("passed"),failure=gate.get("reasons"),excluded_physical=gate.get("physical_review"))


def equal_time(root,groups,cold=False):
    cells = checked(root,groups)["discovery"]
    target = root/"target/trials.json.gz"
    if sha256_file(target)!=read_json(root/"gate.json")["banks"]["target"]["trials"]:
        raise ValueError("Native timing source changed")
    native = read_json(target)
    costs = []
    by_arm = defaultdict(list)
    for (scene,a,s),cell in sorted(cells.items()):
        cumulative,orders = {},{}
        for arm,r in cell.items():
            path = root/f"evaluation/paid/{a}/s{s}/discovery/{arm}.json.gz"
            q = read_json(path)["result"]["queries"]
            cost = [v["adaptation_s"]+v["selection_s"]+v["feedback"]["execution_s"] for v in q]
            total = fsum(cost)
            if (abs(total-r["adaptation_s"]-r["selection_s"]-r["execution_s"])>1.e-8 or min(cost)<=0):
                raise ValueError("Timing drift")
            rows = [native[a][v["index"]] for v in q]
            orders[arm] = [v["index"] for v in q]
            if any(v["feedback"]["execution_s"]!=z["wall_s"] for v,z in zip(q,rows,strict=True)):
                raise ValueError("Different native clock")
            if cold:
                cost = [z.get("elapsed",z["wall_s"])+v["adaptation_s"]+v["selection_s"]
                        for z,v in zip(rows,q,strict=True)]
            cumulative[arm] = np.cumsum(cost)
        # Common horizon stops at the earliest full trajectory. No extension beyond 180.
        seconds = float(min(t[-1] for t in cumulative.values()))
        measures = {}
        for arm,times in cumulative.items():
            n = int(np.searchsorted(times,seconds,side="right"))
            r = cell[arm]
            hits = r["curve"][n-1] if n else 0
            measures[arm] = dict(queries=n,hits=hits,full_hits=r["hits"],full_seconds=float(times[-1]),
                elapsed_s=r["wall_s"],execution_s=fsum(cost_row.get("elapsed",cost_row["wall_s"]) for cost_row
                   in (native[a][j] for j in orders[arm])) if cold else r["execution_s"],simulation_s=r["simulation_s"],
                selection_s=r["selection_s"],adaptation_s=r["adaptation_s"],
                resident_bytes=r["resources"]["sampled_peak_cpu_bytes"],
                gpu_allocated_bytes=r["resources"]["peak_cuda_allocated_bytes"])
            by_arm[arm].append(measures[arm])
        costs.append(dict(scene=scene,ads=a,seed=s,common_seconds=seconds,measures=measures))
    stats = {a:{k:(max if k.endswith("bytes") else lambda v:float(np.mean(v)))([r[k] for r in rows])
                for k in rows[0]} for a,rows in by_arm.items()}
    return dict(groups={g:sha256_file(root/f"evaluation/{g}/gate.json") for g in groups},by_arm=stats,
                pairs=costs,scope="Online cost sensitivity after fixed training. Sum the recorded per-call native "
                  "wall time and the measured adaptation and selection costs. Use the shortest complete "
                  "trajectory as each paired horizon. No extrapolation. Excludes startup, IPC and unallocated "
                  "overhead. Elapsed selector wall time includes process startup and ledger, excludes native run. "
                  "No end-to-end acceleration claim.")


def inventory():
    blocks = {}
    for base in (OUT/"screen",OUT/"confirmation/screen"):
        for path in sorted(base.rglob("resources.json")):
            if (path.parent/"gate.json").exists():
                blocks[path.parent.relative_to(OUT).as_posix()] = block(path.parent)
    estimates,methods,models = {},{},{}
    pilots = [OUT/"pilot"/k for k in ("ramp_arrival_strata","highway_merge")]
    banks = sorted(p.parent for p in (OUT/"confirmation/banks").glob("*/registration.json"))
    for root in pilots+banks:
        name = root.name
        for split in ("history","target"):
            path = root/split
            if (path/"verification.json").exists():
                blocks[path.relative_to(OUT).as_posix()] = block(path)
        if root in pilots and (root/"gate.json").exists():
            estimates[name] = {part:dict(seconds_per_episode=r["elapsed_s"]/r["total"],
                bytes_per_episode=r["per_trace_bytes"],workers=[v["workers"] for v in r["launches"]])
                for part in ("history","target")
                for r in [blocks[(root/part).relative_to(OUT).as_posix()]]}
        groups = [g for g in GROUPS if (root/f"evaluation/{g}/gate.json").exists()]
        if ("cpu" in groups and (root in pilots or len(groups)==len(GROUPS))
                and (root/"coverage.json").exists() and read_json(root/"coverage.json")["qualified"]):
            methods[name+" · 付费账本"] = equal_time(root,groups)
            methods[name+" · 含环境初始化与核验"] = equal_time(root,groups,cold=True)
        for p in sorted((root/"models").glob("*/receipt.json")):
            models[p.parent.relative_to(OUT).as_posix()] = read_json(p)
    extra = {}
    for folder in (OUT/"qualification",OUT/"screen/ramp_with_leading_passer/base/diagnosis"):
        for p in folder.rglob("*.json.gz"):
            if p.name=="trials.json.gz":
                continue
            data = read_json(p)
            if not isinstance(data,dict) or not ("trace" in data or "trajectory" in data):
                continue
            section = p.relative_to(OUT).parts
            key = "/".join(section[:2] if section[0]=="qualification" else section[:4])
            counts = extra.setdefault(key,dict(n=0,bytes=0))
            counts["n"] += 1
            counts["bytes"] += p.stat().st_size
    interrupted = OUT/"confirmation/reactive_storage.json"
    result = dict(script=sha256_file(Path(__file__)),blocks=blocks,extra_traces=extra,training=models,online=methods,
        interrupted=[read_json(interrupted)] if interrupted.exists() else [],
        pilot_extrapolation=estimates,total_native_complete=sum(v["total"] for v in blocks.values()),
        scope="Completed native screen tiers and verified bank splits. Qualification and diagnostic trace files separate. "
              "Runs in progress excluded. Sum of worker durations is not elapsed wall time. "
              "Throughput includes verification within each launch and depends on concurrent load.")
    write_json(OUT/"resources.json",result)
    lines = ["# 低率实验资源清单","","统计已完成并通过摘要复核的体检档与先导、确认分库。"
             "各行墙钟为该分库所有启动的实测用时之和。并行任务存在时间重叠，不能按行相加估算总历时。",
             "","|分库或体检档|原生次数|等效仿真 h|墙钟 min|次数/s|单轨迹 KiB|单进程峰值 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in blocks.items():
        lines.append(f"|{k}|{r['total']}|{r['simulation_s']/3600:.2f}|{r['elapsed_s']/60:.2f}|"
                     f"{r['throughput']:.2f}|{r['per_trace_bytes']/1024:.2f}|{r['peak_worker_bytes']/2**20:.1f}|")
    lines.extend(["",f"表内共 {result['total_native_complete']:,} 次原生执行。另列能力验收与诊断的 "
                  f"{sum(r['n'] for r in extra.values()):,} 份存档轨迹。单轨迹大小仅计压缩原生文件。",
                  "","[离线训练、各轮启动、体检失败原因和逐种子在线耗时](resources.json)包含各分项原始数值。"])
    if result["interrupted"]:
        lines.extend(["","[双切入的中断记录](confirmation/reactive_storage.json)保留首次写入失败的登记。"
                      "该次未生成完整回执，无法恢复被取消前实际执行的次数，未计入上述合计。"])
    for name,stats in methods.items():
        lines.extend(["",f"## {name}","","每个目标和种子内，以已完成对照中最快完成 180 次的累计成本为共同时间窗，"
            "各方法仅计窗内完整的查询。累计成本取每次原生执行墙钟、选择和适配时间之和。"
            "该估算未分摊离线训练、进程启动和通信开销。选择器实测墙钟含启动及账本，不含预先采集的原生执行。"
            "表中为任务与种子的均值，显存取最大值。","","|方法|等时次数|等时命中|180 次命中|适配 s|选择 s|原生 s|选择器墙钟 s|显存 MiB|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for k,r in stats["by_arm"].items():
            lines.append(f"|{k}|{r['queries']:.1f}|{r['hits']:.2f}|{r['full_hits']:.2f}|{r['adaptation_s']:.2f}|"
                         f"{r['selection_s']:.2f}|{r['execution_s']:.2f}|{r['elapsed_s']:.2f}|{r['gpu_allocated_bytes']/2**20:.1f}|")
    (OUT/"resources.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(result["total_native_complete"],extra,list(methods))


if __name__=="__main__":
    inventory()
