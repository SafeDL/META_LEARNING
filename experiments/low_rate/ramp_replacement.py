"""Open a replacement batch only after validating the complete prior screening evidence."""

from experiments.storage import read_json, freeze, sha256_file
from .design import OUT, MD, MD_ALT
from .screen_gate import audit
from .stratified_ramp import ROOT, preregister, run


def activate():
    preregister()
    sequence = [(MD,["base","open","tight_more"]), (MD_ALT,["base","open","open_more"])]
    evidence = {}
    reasons = []
    for scene,levels in sequence:
        for tier,level in enumerate(levels):
            root = OUT/"screen"/scene/level
            report = audit(scene,level)
            if report["passed"] or report["physical_review"] not in ([],["md_sac_hist"]):
                raise ValueError("Unexpected eligibility or new physical issue")
            if report["physical_review"]:
                r = report["summary"]["md_sac_hist"]
                if r["background"] or r["early"] or r["noncollision_offroad"]<=9:
                    raise ValueError("Unexplained physical trigger")
            if tier<2 and report["direction"]+("_more" if tier else "")!=levels[tier+1]:
                raise ValueError("Blind tier order mismatch")
            gate = root/"gate.json"
            evidence[gate.relative_to(OUT).as_posix()] = sha256_file(gate)
            reasons.append(dict(scene=scene,level=level,reasons=report["reasons"],
                                history_union=report["history_union"],core=report["core"],
                                sac_exits=report["summary"]["md_sac_hist"]["noncollision_offroad"]))
    review_path = OUT/"screen"/MD_ALT/"base/diagnosis/review.json"
    review = read_json(review_path)
    if review["empty"]["offroad"] or review["merger"]["offroad"] or review["both"]["offroad"]!=89:
        raise ValueError("Unresolved leading passer diagnosis")
    evidence[review_path.relative_to(OUT).as_posix()] = sha256_file(review_path)
    freeze(ROOT/"activation.json",dict(evidence=evidence,reasons=reasons,
        diagnosis="Among 89 noncollision SAC exits on the leading-passer base domain the same "
                  "seed reproduced all 89 solid-line exits. No exits without the leading passer. "
                  "Reject domain with original actors and native termination unchanged."))


if __name__=="__main__":
    activate()
    run()
