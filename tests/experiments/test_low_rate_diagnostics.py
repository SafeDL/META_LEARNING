import math
from collections import Counter

import numpy as np
import pytest

from experiments.low_rate.confirmation_design import (
    CROSS,
    CUTOUT,
    DOUBLE,
    FIELDS,
    KINDS,
    LEFT,
    LEVELS,
    SHARES,
    SLOTS,
    TEE,
    WEAVE,
    WEAVING,
    highway_key,
    junction_key,
    sample,
)
from experiments.low_rate.pilot_roles import compare_sets
from experiments.low_rate.score_ablation import weight_error
from testing_methods.history_transfer.joint_likelihood import MarginScale

STATIONS = {LEFT:[[(86.42,61.04),(94.31,46.46)]],TEE:[[(111.76,111.76),(111.76,67.20)]],
            CROSS:[[(91.26,55.5),(94.76,52.)]],WEAVE:[[(s,s),(s,s-9.17)] for s in (80.59,88.59,96.59)]}


def test_disjoint_strata_and_physical_units():
    assert set(SLOTS)=={WEAVING,DOUBLE,CUTOUT,LEFT,TEE,CROSS}
    assert len(KINDS)==12
    seen = set()
    for i,(scene,kind) in enumerate(KINDS.items()):
        for j,level in enumerate(LEVELS):
            seed = 85000+100*i+j
            d = sample(scene,level,200,seed,seen,STATIONS)
            a,b = SHARES[kind][j]
            assert Counter(d["strata"])=={0:a,1:b,2:200-a-b}
            if level=="base":
                assert d==sample(scene,level,200,seed,set(),STATIONS)
            for x in d["coordinates"]:
                units = 100*np.array(x[1:])
                assert abs(units-units.round()).max()<1.e-10
                if kind in FIELDS:
                    assert len(x)==len(FIELDS[kind])+1
                    assert highway_key(kind,x) in seen
                else:
                    assert junction_key(kind,x,STATIONS) in seen
    assert len(seen)==12*5*200


def test_brake_and_guard_limits():
    assert highway_key(CUTOUT,["left",27,24,3,12,.75,31,3,1.9,5])=="brake"
    assert highway_key(WEAVING,["right",26,15,6,5,.8,13,7,2.3])=="guard"
    assert highway_key(DOUBLE,["left",27,23,6,20,.7,37,4,1.2])=="late_second"
    assert junction_key(LEFT,[0,25,8,7,.65,7,-.8],STATIONS)=="background_crossing"


@pytest.mark.parametrize("coefficient",[0.,.1])
def test_score_likelihood_check(coefficient):
    p = np.array([.4,.6])
    mu = np.array([.1,-.3])
    likelihood = p*(np.exp(-.5*mu**2)/math.sqrt(2*math.pi))**coefficient
    q = dict(feedback=dict(collision=True,safety=dict(rss_margin=.3)),
             prequery_component_probabilities=p,prequery_rss_means=mu,prequery_rss_variances=[1.,1.],
             prequery_component_weights=[.5,.5],component_weights_after_query=likelihood/likelihood.sum(),
             prequery_log_likelihood=np.log(likelihood))
    assert weight_error([q],MarginScale(.3,.5),coefficient)<1.e-12
    with pytest.raises(ValueError):
        weight_error([q],MarginScale(.3,.5),.1-coefficient)


def test_contact_overlap_preserves_unique_case_ids():
    counts = compare_sets({3,4,5,6},{3,5,7},{3,4,9})
    assert counts==dict(total=4,ours=2,reference=2,common=1,only_ours=[5],only_reference=[4],neither=[6])


def test_allocation_decomposition_excludes_paid_cases():
    from experiments.low_rate.strata_review import decompose
    z = [0,0,0,1,1,1,2]
    y = [1,1,0,0,0,0,1]
    r = decompose(z,y,[0,6,1,3,2],prefix=2)
    assert r["remaining_n"]==[2,3,0] and r["remaining_k"]==[1,0,0]
    assert r["same_allocation"]["hits"]==3
    assert r["same_allocation"]["aurc"]==pytest.approx(8/9)
    for endpoint in ("aurc","hits"):
        assert sum(r[k][endpoint] for k in ("uniform","between","within"))==pytest.approx(r["actual"][endpoint])
    zero = decompose(z,[0]*7,[1,2,0,6,5],prefix=2)
    assert zero["actual"]==dict(aurc=None,hits=0.)


def test_checkpoint_changes_preserve_parent_only_labels():
    from experiments.low_rate.lineage_impact import partition_coordinates
    def inputs(flags):
        return [dict(coordinate=[i],collision=flag) for i,flag in enumerate(flags)]
    p,q = inputs([1,1,0,0]),inputs([0,1,1,0])
    assert partition_coordinates(p,q)==dict(both=[1],added=[2],removed=[0],neither=[3])
    with pytest.raises(ValueError):
        partition_coordinates(p,q[::-1])


def test_public_brake_graph_has_continuous_stopping_distance():
    from experiments.low_rate.confirmation_graph import displacement
    assert displacement(10.,2.,2.,4.)==(20.,10.)
    assert displacement(10.,2.5,2.,4.)==pytest.approx((25.-1/6,9.))
    assert displacement(10.,4.75,2.,4.)==pytest.approx(displacement(10.,10.,2.,4.))
