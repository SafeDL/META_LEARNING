"""Evaluate blind screening criteria on complete shared-coordinate blocks only."""

import argparse
from collections import Counter

from experiments.storage import freeze, read_json, sha256_file

from .design import HW, HW_ALT, HW_H, LEVELS, MD, MD_ALT, MD_H, NAMES, OUT, register


def classify(rows, history, lineages, highway):
    if not set(history) <= rows.keys() or len(history) != 4 or len(set(history)) != 4:
        raise ValueError("Invalid historical roster")
    union = sum(any(rows[a][i]["collision"] for a in history) for i in range(200))
    summaries, flags = {}, []
    for name, cases in rows.items():
        hits = sum(r["collision"] for r in cases)
        early = sum(r["first_collision_s"] is not None and r["first_collision_s"] <= 1 for r in cases)
        exits = sum(r["noncollision_offroad"] for r in cases)
        background = sum(r["background_contact"] for r in cases)
        partners = Counter()
        if highway:
            partners.update(r["partner"] for r in cases if r["collision"])
            exposure = dict(merge=sum(r["merged"] for r in cases),
                            lead_closure=sum(r["constant_closure"] for r in cases))
        else:
            for r in cases:
                if r["collision"]:
                    partners.update(next(p for _,p,_ in r["contacts"] if p))
            exposure = {role:sum(r["first_visible"][role] is not None for r in cases)
                        for role in ("ramp_merger","adj_passer")}
        if exits >= 10 or early > 3 or background or min(exposure.values()) == 0 or None in partners:
            flags.append(name)
        if name in history:
            group = "history"
        elif 6 <= hits <= 19:
            group = "core"
        elif 20 <= hits <= 32:
            group = "adjacent"
        elif name == "cbf_qp" and 3 <= hits <= 5:
            group = "ultra"
        else:
            group = "below" if hits < 6 else "above"
        summaries[name] = dict(group=group, collisions=hits, early=early, noncollision_offroad=exits,
                               background=background, partners=dict(partners), exposure=exposure,
                               lineage=lineages[name])
    core = [a for a,r in summaries.items() if r["group"]=="core"]
    groups = sorted({lineages[a] for a in core})
    targets = [r["collisions"] for a,r in summaries.items() if a not in history]
    reasons = []
    if union > 50:
        reasons.append("history union above 50")
    if not union:
        reasons.append("no historical collision")
    if len(core)<3:
        reasons.append("fewer than three core targets")
    if len(groups)<2:
        reasons.append("fewer than two independent core lineages")
    if flags:
        reasons.append("physical review required")
    outward = union>50 or sum(h>19 for h in targets)>sum(h<6 for h in targets)
    return dict(summary=summaries, history_union=union, core=core, core_lineages=groups,
                qualified=[a for a,r in summaries.items() if r["group"] in ("core","adjacent","ultra")],
                physical_review=flags, passed=not reasons, reasons=reasons,
                direction="open" if outward else "tight")


def audit(scene, level):
    bank = register()["banks"][scene][level]["coordinates"]
    root = OUT/"screen"/scene/level
    contract = read_json(root/"registration.json")
    digest = sha256_file(root/"registration.json")
    path = root/"trials.json.gz"
    rows = read_json(path)
    highway = scene in (HW, HW_ALT)
    roster = list(contract["actors"]) if highway else contract["roster"]
    if set(rows) != set(roster) or len(bank) != 200 or len(set(map(tuple,bank))) != 200:
        raise ValueError("Incomplete screening")
    for name,cases in rows.items():
        for i,(coord,r) in enumerate(zip(bank,cases,strict=True)):
            native = root/"native"/name/f"{i:04d}.json.gz"
            if (r["registration"] != digest or r["ads"] != name or r["coordinate"] != coord
                    or r["file_sha256"] != sha256_file(native)
                    or r["collision"] != (r["first_collision_s"] is not None)):
                raise ValueError(native)
    lineages = {a:contract["actors"][a]["actor"]["lineage"] if highway else a for a in roster}
    result = classify(rows, HW_H if highway else MD_H, lineages, highway)
    next_step = None
    if result["physical_review"]:
        next_step = "diagnose"
    elif not result["passed"]:
        if level == "base":
            next_step = [scene,result["direction"]]
        elif level in ("open","tight"):
            next_step = [scene,result["direction"]+"_more"]
        elif scene in (HW,MD):
            next_step = [HW_ALT if highway else MD_ALT,"base"]
        else:
            next_step = "register replacement"
    if not highway and result["history_union"]>50 and result["summary"]["md_ppo_expert"]["collisions"]>40:
        result["ippo_swap"] = "review" if "ippo_inter" in roster else "ineligible, failed braking qualification"
    return freeze(root/"gate.json",dict(**result, next_step=next_step,
        registration=digest, trials=sha256_file(path), resources=read_json(root/"resources.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene",choices=NAMES)
    parser.add_argument("level",choices=LEVELS)
    result = audit(**vars(parser.parse_args()))
    for name,row in result["summary"].items():
        print(name,row["collisions"],row["early"],row["noncollision_offroad"],row["background"])
    print(result["history_union"],result["reasons"],result["next_step"])
