import pytest

from experiments.low_rate.confirmation_results import (
    FACTORS,
    PLATFORMS,
    PRIMARY,
    adjust,
    aggregate,
    recall,
)


def test_unbalanced_cohort_does_not_overweight_more_scenes_or_seeds():
    rows = {("crossing","a",11):(2,2),("merge","a",11):(0,3),
            ("merge","a",23):(0,3),("turn","b",11):(1,4),("turn","c",11):(0,0)}
    summary = recall(rows,lambda x:x)
    assert summary["macro"]["n_ads"]==2 and summary["n_tasks"]==3
    assert summary["macro"]["estimate"]==pytest.approx(.375)
    assert summary["micro"]["estimate"]==pytest.approx(3/9)
    assert aggregate(rows,lambda x:x[0]/x[1] if x[1] else None)==pytest.approx(.375)
    assert aggregate(rows,lambda x:x[0])==pytest.approx(2/3)
    assert aggregate(rows,lambda x:None) is None


def test_no_holm_shrinkage_from_missing_platform_or_empty_endpoint():
    results = {p:dict(contrasts={k:dict(aurc=dict(macro=dict(p=.01))) for k in
               [*PRIMARY,*("rss_"+j for j in FACTORS)]}) for p in PLATFORMS}
    with pytest.raises(ValueError):
        adjust({"highway":results["highway"]})
    results["metadrive"]["contrasts"]["strict"]["aurc"]["macro"].clear()
    tests = adjust(results)
    assert tests["primary"]["metadrive/strict"]["holm"] is None
    assert tests["primary"]["highway/gp50"]["holm"]==pytest.approx(.04)
    assert tests["rss"]["highway/rss_online"]["holm"]==pytest.approx(.06)
