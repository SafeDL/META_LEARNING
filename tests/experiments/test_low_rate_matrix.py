"""No target-bank reads. Exercise pairing, redaction, metrics and receipt tampering."""
import numpy as np
import pytest

from experiments.domain import Domain
from experiments.low_rate.matrix import paid, trial
from experiments.low_rate.scoring import discovery, prediction, support
from experiments.low_rate.selection import ARMS, FIXED, RSS, arm_inputs, permutation
from experiments.schema import Scenario
from experiments.storage import read_json, write_json


def synthetic():
    domain = Domain({"m":(0.,1199.)},{"m":1.},{})
    cases = [Scenario(f"test/{i:04d}","test",{"m":float(i)}) for i in range(1200)]
    rows = [dict(collision=i%23==1,partner="lead",wall_s=.2,seconds=10.,rss=-.6,quality=-.1)
            for i in range(1200)]
    return domain,cases,rows


def test_no_source_and_redaction():
    _,cases,rows = synthetic()
    raw = arm_inputs("strict",1,{})
    assert raw["sources"] is None and not raw["pretrained"].deep
    assert raw["margin_scale"].mean==0 and raw["margin_scale"].std==1
    for arm in ARMS:
        reply = paid(cases[0],rows[0],arm).feedback.to_dict()
        assert "trajectory" not in reply and "role_margins" not in reply
        assert ("rss_margin" in reply["safety"])==(arm in RSS)
        assert (reply["safety"]["driving_quality_score"] is not None)==(arm=="scenario_fuzz")
        assert reply["safety"]["min_clearance_m"] is None


def test_support_and_right_censoring():
    d,c,rows = synthetic()
    x = d.features(c)
    y = np.zeros(1200,dtype=bool)
    info,masks = support(x[:0],x,y)
    assert info["share"] is None and info["radius"] is None and masks["1.0"].all()
    result = discovery(list(range(180)),y,masks,rows)
    assert result["aurc"] is None and result["q50"] is None and result["first"] is None
    y[[0,20,179,220,221,222,223]] = True
    info,masks = support(x[[0,0]],x,y)
    assert info["radius"]==0 and info["outside"]["1.0"]==6
    info,masks = support(x[[0,0,10]],x,y)
    assert info["components"]==[4] and info["unique_history"]==2
    result = discovery(list(range(180)),y,masks,rows)
    assert result["hits"]==3 and result["aurc"]==pytest.approx(321/1120)
    assert result["q50"] is None and result["first"]==1
    # At index 20 the nearest point is exactly one radius away.
    assert result["outside"]["1.0"]=={"100":0,"180":1}
    assert result["outside"]["0.75"]=={"100":1,"180":2}


def test_fixed_disjoint_and_tie():
    order = permutation(1200,11)
    y = np.zeros(1200,dtype=bool)
    y[order[:100]] = True
    y[min(order[100:])] = True
    snapshots = [dict(paid_queries=t,observed_indices=order[:t],probabilities=[.5]*1200) for t in FIXED]
    result = prediction(dict(prediction_snapshots=snapshots),order[:100],order,y)
    assert all(r["top20"]==1 and r["k"]==1 and r["brier"]==.25 for r in result["scores"].values())
    snapshots[0]["observed_indices"].reverse()
    with pytest.raises(ValueError):
        prediction(dict(prediction_snapshots=snapshots),order[:100],order,y)


def test_isolated_receipt(tmp_path):
    d,c,rows = synthetic()
    spec = dict(arm="random",mode="discovery",seed=23)
    path = tmp_path/"random.json.gz"
    masks = {"1.0":np.ones(1200,dtype=bool)}
    first = trial(path,spec,d,c,rows,{},masks)
    assert trial(path,spec,d,c,rows,{},masks)==first
    data = read_json(path)
    assert data["result"]["selected_indices"]==permutation(1200,23)[:180]
    data["result"]["queries"][3]["feedback"]["collision"] = "changed"
    write_json(path,data)
    with pytest.raises(ValueError,match="Feedback drift"):
        trial(path,spec,d,c,rows,{},masks)
