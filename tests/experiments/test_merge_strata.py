from collections import Counter

from experiments.low_rate.design import HW, LEVELS, feasible, native_key
from experiments.low_rate.merge_strata import NAMES, QUOTAS, sample


def test_sampling_disjoint_screen_and_formal():
    seen = set()
    for scene in NAMES:
        for i,level in enumerate(LEVELS):
            n = len(seen)
            first = sample(scene,level,200,i+77100,seen)
            assert len(seen)==n+200
            assert all(feasible(HW,row) and native_key(HW,row) in seen for row in first["coordinates"])
            assert Counter(row[0] for row in first["coordinates"])=={"left":100,"right":100}
            a,b = QUOTAS[scene][i]
            assert Counter(first["strata"])=={0:a,1:b,2:200-a-b}
            for group,row in zip(first["strata"],first["coordinates"],strict=True):
                assert row[4]/row[3]>row[5]+.65
                if group==0:
                    assert row[2]/row[3]<=10
    sample(NAMES[0],"base",800,79001,seen)
    sample(NAMES[0],"base",1200,79002,seen)
    assert len(seen)==4000
