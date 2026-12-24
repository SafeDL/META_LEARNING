import pytest

from experiments.low_rate.paired import FACTORS, SEEDS, contrast, effect, holm, metric


def observations():
    result = {}
    for scene,target,k,n in [("s1","d1",10,4),("s2","d1",20,4),("s1","d2",40,-2),("s2","d3",0,0)]:
        for seed in SEEDS:
            result[scene,target,seed] = {a:dict(k=k,prefix=0,hits=h,curve=[h]*180)
                                         for a,h in [("joint",max(n,0)),("strict",max(-n,0))]}
    return result


def test_equal_ads_weight_and_micro_recompute():
    data = observations()
    result = contrast(data,dict(joint=1,strict=-1),metric("r180"),inference=True)
    assert result["macro"]["estimate"]==pytest.approx(.125)
    assert result["pooled"]["estimate"]==pytest.approx(6/70)
    assert result["macro"]["p"]==1
    assert result["n_tasks"]==3 and len(result["undefined"])==5
    assert result["wins"]==2 and result["losses"]==1
    assert result["loss"]==pytest.approx(.05/3)
    hits = contrast(data,dict(joint=1,strict=-1),metric("hits"))
    assert hits["n_tasks"]==4 and hits["ties"]==1
    data.pop(("s1","d1",11))
    with pytest.raises(ValueError):
        contrast(data,dict(joint=1,strict=-1),metric("hits"))


def test_factorial_and_multiplicity():
    data = {("s","d",s):{a:dict(k=5,prefix=0,hits=n) for a,n in
              dict(binary=1,online=2,offline=2,joint=5).items()} for s in SEEDS}
    for weights in FACTORS.values():
        r = contrast(data,weights,metric("hits"))
        assert r["macro"]["estimate"]==2
        assert r["macro"]["interval"] is None
    assert holm({"a":.01,"b":.02,"c":.021})==pytest.approx(dict(a=.03,b=.04,c=.04))
    assert effect([(1,1)]*4,inference=True)["p"]==.125
    assert effect([])["estimate"] is None
