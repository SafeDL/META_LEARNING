import pytest

from experiments.low_rate.blind_gate import assess, group, next_step
from experiments.low_rate.route_checks import CROSS, ROLES, TEE, WEAVE


def roster(kind):
    names = ["h0","h1","h2","h3","t0","t1","t2","t3","cbf_qp"]
    counts = [1,20,10,35,6,12,19,20,4]
    rows = {a:[dict(ads=a,coordinate=[0,i],collision=i<n,first_collision_s=2. if i<n else None,
                 error=0.,noncollision_offroad=False,background_contact=False,
                 contacts=[[20,[ROLES[kind][0]],[]]] if i<n else [],
                 first_visible=dict.fromkeys(ROLES[kind],0),passed_conflicts=i>=n,arrival=False)
               for i in range(200)] for a,n in zip(names,counts,strict=True)}
    return rows,names[:4],{a:a for a in names}


def test_eligibility_and_predeclared_filter():
    rows,h,lineages = roster(CROSS)
    g = assess(CROSS,rows,h,lineages)
    assert g["passed"] and g["history_union"]==35
    assert g["core"]==["t0","t1","t2"]
    assert g["qualified"]==[*g["core"],"t3","cbf_qp"]
    assert group("other",4,h)=="below"
    assert group("cbf_qp",2,h)=="below"
    assert group("other",32,h)=="adjacent"
    assert group("other",33,h)=="above"
    lineages.update(t0="a",t1="a",t2="a")
    assert not assess(CROSS,rows,h,lineages)["passed"]
    rows["t0"][0]["coordinate"] = [0,1000]
    with pytest.raises(ValueError):
        assess(CROSS,rows,h,lineages)


def test_st_transition_and_contact_review():
    rows,h,ids = roster(TEE)
    names = (TEE,WEAVE)
    for i in range(80,89):
        rows["t1"][i]["noncollision_offroad"] = True
    assert next_step(assess(TEE,rows,h,ids),names,TEE,0)=="admit"
    rows["t1"][89]["noncollision_offroad"] = True
    g = assess(TEE,rows,h,ids)
    assert not g["passed"] and next_step(g,names,TEE,0)==[WEAVE,"base"]
    rows["h0"][88]["background_contact"] = True
    assert next_step(assess(TEE,rows,h,ids),names,TEE,0)=="diagnose"


def test_only_two_adjustments_per_candidate():
    rows,h,ids = roster(TEE)
    names = (TEE,WEAVE)
    for i in range(140,170):
        rows["h3"][i].update(collision=True,first_collision_s=2.,contacts=[[20,["main_stream"],[]]])
    g = assess(TEE,rows,h,ids)
    assert g["history_union"]==65
    assert next_step(g,names,TEE,0)==[TEE,"open"]
    assert next_step(g,names,TEE,1)==[TEE,"open_more"]
    assert next_step(g,names,TEE,2)==[WEAVE,"base"]
    assert next_step(g,names,WEAVE,2)=="replace"


def test_aggregate_coverage_is_required_before_any_bank():
    from experiments.low_rate.confirmation_bank import coverage
    def slot(size):
        return dict(roster=dict(target=list(range(size))),screen_core=[0,1,2])
    selected = {i:slot(6) for i in range(6)}
    pilots = {"a":slot(6),"b":slot(6)}
    valid = coverage(selected,pilots)
    assert (valid["tasks"],valid["core"],valid["confirmation_core"])==(48,24,18)
    assert not valid["short"]
    selected[3] = slot(5)
    missing = coverage(selected,pilots)
    assert missing["short"] and missing["priority"][0]==3
    selected[3] = slot(7)
    selected[3]["screen_core"] = [0,1]
    assert coverage(selected,pilots)["short"]
