"""Recheck fixed-suite receipts without calling training, replay or publication code."""

from collections import Counter, defaultdict
from statistics import mean

from experiments.evaluation.discovery_headroom import paired_results, check
from experiments.regression import matrix as m
from experiments.regression.statistics import contrasts
from experiments.source_registration import maintained_path
from experiments.storage import read_json, sha256_file, write_json
from .design import OUT, ROOT


def audit():
    report = paired_results(m.OUT)
    index = ROOT/"results/atbd/interactive/stage3/fixed_regression_g4.json"
    g4 = read_json(index)
    cases = {tuple(row["case"]):row for row in g4["rows"]}
    check(len(cases) == len(g4["rows"]) == len(report["rows"]) == 48, index)
    original = {(r["policy"],r["scene"],r["version"]):r for r in report["rows"]}
    check(cases.keys() == original.keys(), index)
    rows = []
    files = {}
    for policy, scene in sorted({(p,s) for p,s,_ in original}):
        print(policy,scene,flush=True)
        for task in m.scene_tasks(policy,scene):
            _,_,version,root,reg,candidates,history,model_path,base,model_spec = task
            key = policy,scene,version
            source = original[key]
            initial = reg["initial_indices"]
            check(len(initial)==20 and len(candidates)==2000,key)
            previous = m.fi.VERSIONS[m.fi.VERSIONS.index(version)-1]
            banks = []
            for v in (previous,version):
                weight = reg["checkpoints"][v]
                if "path" in weight:
                    file = ROOT/maintained_path(weight["path"])
                    if not file.exists() and policy == "ppo" and v != "h0":
                        file = m.fi.paths_for_version(root/"reference",v)[0]
                    check(sha256_file(file)==weight["sha256"],file)
                    files[file.relative_to(ROOT).as_posix()] = weight["sha256"]
                path = root/"truth"/m.fi.VERSION_DIRECTORIES[v]/"sealed.json"
                bank = read_json(path)
                check(bank["version"]==v and bank["checkpoint_sha256"]==weight["sha256"]
                      and [q["scenario_id"] for q in bank["feedback"]]==[s.scenario_id for s in candidates]
                      and bank["collisions"]==sum(q["collision"] for q in bank["feedback"]),path)
                files[path.relative_to(ROOT).as_posix()] = sha256_file(path)
                banks.append(bank)
            prior, current = banks
            changed = prior["checkpoint_sha256"] != current["checkpoint_sha256"]
            check(changed == source["checkpoint_changed"],key)
            metrics = {}
            check(set(source["metrics"]) == set(source["receipts"]),key)
            for method, receipt in source["receipts"].items():
                path = ROOT/maintained_path(receipt["path"])
                check(sha256_file(path)==receipt["sha256"],path)
                result = m.audited_metrics(path,current,prior,initial)
                expected = {k:v for k,v in source["metrics"][method].items() if k!="resources"}
                check(result==expected,path)
                saved = read_json(path)
                if method=="unified":
                    spec = saved["specification"]
                    check(spec["checkpoint_file_sha256"]==sha256_file(model_path)
                          and spec["archive_fingerprints"]==m.archive_fingerprints(history)
                          and spec["models"]==[m.model_version(base)]*2
                          and spec["lambda_r"]==spec["lambda_w"]==.1,path)
                total = current["collisions"]
                result["recall_500"] = (sum(q["feedback"]["collision"] for q in saved["query_ledger"][:500])
                                        /total if total else None)
                metrics[method] = result
            legacy = cases[key]
            check(sha256_file(ROOT/maintained_path(legacy["receipt"]["path"]))==legacy["receipt"]["sha256"],key)
            rows.append(dict(policy=policy,scene=scene,version=version,checkpoint_changed=changed,
                        checkpoints=[b["checkpoint_sha256"] for b in banks], metrics=metrics,
                        receipts=source["receipts"],model_sha256=sha256_file(model_path),
                        model=str(model_path.relative_to(ROOT)), initial_indices=initial))
    updated = [r for r in rows if r["checkpoint_changed"]]
    fixed = [r for r in rows if not r["checkpoint_changed"]]
    new = [r for r in updated if r["metrics"]["unified"]["new_collisions"]]
    check(Counter(r["policy"] for r in updated)=={"ppo":12,"dqn_continual":4,"continuous_sac":2}
          and len(fixed)==30 and len(new)==15,"chain totals")
    groups = {}
    for label,subset in (("updated",updated),("fixed",fixed),("updated_with_new",new)):
        methods = sorted({k for r in subset for k in r["metrics"]})
        summary = {}
        for method in methods:
            matched = [r for r in subset if method in r["metrics"]]
            summary[method] = dict(n=len(matched),summary=contrasts(matched,method),absolute={})
            for field in ("logical_queries","recall_500","q90","auc_500","new_in_first_100","new_collisions"):
                cells = defaultdict(lambda:defaultdict(list))
                for r in matched:
                    y = r["metrics"][method][field]
                    if y is not None:
                        cells[r["policy"]][r["scene"]].append(y)
                by_policy = {p:mean(mean(v) for v in x.values()) for p,x in cells.items()}
                summary[method]["absolute"][field] = dict(by_policy=by_policy,
                    mean=mean(by_policy.values()) if by_policy else None)
        groups[label] = dict(n=len(subset), methods=summary)
    return dict(rows=rows,groups=groups,banks=files,receipt_count=sum(len(r["metrics"]) for r in rows),
                g4_index_sha256=sha256_file(index),g4_receipts_verified=len(cases))


if __name__ == "__main__":
    result = audit()
    write_json(OUT/"audit/fixed_suite.json",result)
    print(len(result["rows"]),result["receipt_count"])
