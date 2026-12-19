"""Eligibility of one complete 200-coordinate screen. No method results are accepted."""
from collections import Counter
from .highway_conflicts import ROLES as HW_ROLES,WEAVING,DOUBLE,CUTOUT
from .route_checks import ROLES as MD_ROLES,TEE,LEFT

REQUIRED = {WEAVING:("first_lane_entry","second_lane_entry","rear_visible"),
            DOUBLE:("first_lane_entry","reactive_handoff","second_command","second_lane_entry","rear_visible"),
            CUTOUT:("lead_clear","reveal","brake","rear_visible")}


def group(actor,count,history):
    if actor in history:
        return "history"
    if 6<=count<=19:
        return "core"
    if 20<=count<=32:
        return "adjacent"
    if actor=="cbf_qp" and 3<=count<=5:
        return "ultra"
    return "below" if count<6 else "above"


def assess(kind,rows,history,lineages):
    highway = kind in HW_ROLES
    roles = (HW_ROLES if highway else MD_ROLES)[kind]
    if (set(rows)!=set(lineages) or len(set(history))!=4 or len(history)!=4
            or not set(history)<set(rows)):
        raise ValueError("Wrong ADS roster")
    coords = [r["coordinate"] for r in rows[history[0]]]
    if len(coords)!=200 or len(set(map(tuple,coords)))!=200:
        raise ValueError("Expected 200 distinct coordinates per tier")
    union = sum(any(rows[a][i]["collision"] for a in history) for i in range(200))
    summaries = {}
    physical = {}
    for a,cases in rows.items():
        if [r["coordinate"] for r in cases]!=coords or any(r["ads"]!=a for r in cases):
            raise ValueError("Incomplete or unpaired screen")
        hits = sum(r["collision"] for r in cases)
        early = sum(r["first_collision_s"] is not None and r["first_collision_s"]<=1. for r in cases)
        exits = sum(r["noncollision_offroad"] for r in cases)
        background = sum(r["background_contact"] for r in cases)
        partners = Counter()
        exposure = Counter()
        for r in cases:
            if r["collision"]!=(r["first_collision_s"] is not None) or not 0<=r["error"]<1.e-12:
                raise ValueError("Invalid physical receipt")
            if r["collision"]:
                names = [r["partner"]] if highway else next((p for _,p,_ in r["contacts"] if p),[])
                if not names or not set(names)<=set(roles):
                    raise ValueError("Unknown collision partner")
                partners.update(names)
            if highway:
                exposure.update(k for k,t in r["exposure"].items() if t is not None)
                if kind==CUTOUT and r["exposure"]["reveal"]==0:
                    raise ValueError("Braker visible before lead departure")
            else:
                exposure.update(k for k,t in r["first_visible"].items() if t is not None)
                if r["passed_conflicts"]:
                    exposure["passage"] += 1
                if r["arrival"]:
                    exposure["arrival"] += 1
        reasons = []
        if exits>=10:
            reasons.append("noncollision departure")
        if early>3:
            reasons.append("early impact")
        if background:
            reasons.append("background contact")
        required = REQUIRED[kind] if highway else (*roles,"passage")
        for key in required:
            if not exposure[key]:
                reasons.append("no exposure "+key)
        if reasons:
            physical[a] = reasons
        summaries[a] = dict(group=group(a,hits,history),lineage=lineages[a],collisions=hits,early=early,
                            noncollision_offroad=exits,background=background,partners=dict(partners),
                            exposure=dict(exposure))
    core = [a for a,r in summaries.items() if r["group"]=="core"]
    qualified = [a for a,r in summaries.items() if r["group"] in ("core","adjacent","ultra")]
    families = sorted({lineages[a] for a in core})
    reasons = []
    if not 1<=union<=50:
        reasons.append("historical collision union outside 1..50")
    if len(core)<3:
        reasons.append("fewer than three core targets")
    if len(families)<2:
        reasons.append("fewer than two independent core lineages")
    if physical:
        reasons.append("physical review required")
    targets = [r["collisions"] for a,r in summaries.items() if a not in history]
    outward = union>50 or sum(h>19 for h in targets)>sum(h<6 for h in targets)
    switch = kind==TEE and any(v["noncollision_offroad"]>=10 for v in summaries.values())
    if kind==LEFT and not any(v["exposure"].get("passage",0) for v in summaries.values()):
        raise ValueError("No successful turn")
    return dict(summary=summaries,history_union=union,core=core,qualified=qualified,
        core_lineages=families,physical_review=physical,passed=not reasons,reasons=reasons,
        role_count=len({p for a in qualified for p in summaries[a]["partners"]}),
        direction="open" if outward else "tight",switch_to_weaving=switch)


def next_step(gate,candidates,scene,tier):
    """A departure on ST triggers its registered fallback, never an adjusted ST domain."""
    if scene not in candidates or tier not in range(3):
        raise ValueError("Invalid blind transition")
    if gate["passed"]:
        return "admit"
    if gate["switch_to_weaving"]:
        if any(flag!="noncollision departure" for flags in gate["physical_review"].values() for flag in flags):
            return "diagnose"
        return [candidates[1],"base"]
    if gate["physical_review"]:
        return "diagnose"
    if tier==2:
        return [candidates[1],"base"] if scene==candidates[0] else "replace"
    return [scene,gate["direction"]+("_more" if tier else "")]
