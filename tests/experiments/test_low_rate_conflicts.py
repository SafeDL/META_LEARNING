"""Synthetic inputs only, no confirmation driving or scenario screening."""
import pytest

from experiments.low_rate.highway_conflicts import CUTOUT, DOUBLE, ROLES, WEAVING, script
from experiments.low_rate.junction_conflicts import classify, placements
from experiments.low_rate.route_checks import CROSS, LEFT, TEE, WEAVE
from experiments.low_rate.route_checks import ROLES as MD_ROLES


@pytest.mark.parametrize("kind",[WEAVING,DOUBLE,CUTOUT])
def test_geometry_mirror_without_physics(kind):
    raw = [27.,30.,5.,25.,.5,28.,4.,1.]+([5.] if kind==CUTOUT else [])
    left,right = [script(kind,[side,*raw]) for side in ("left","right")]
    assert tuple(left)==ROLES[kind]
    for k in left:
        assert left[k][0]==right[k][0] and left[k][2:4]==right[k][2:4]
        assert left[k][1]+right[k][1]==8.
    if kind==DOUBLE:
        assert left["second_cutin"][3] is None
    if kind==CUTOUT:
        assert left["lead_cutout"][4]==0 and right["lead_cutout"][4]==8


@pytest.mark.parametrize("kind",[CROSS,LEFT,TEE,WEAVE])
def test_contact_categories(kind):
    roles = MD_ROLES[kind]
    a,b = roles
    assert classify([("ego",a),(b,"ego"),(a,b)],roles)==(sorted(roles),[tuple(sorted(roles))])
    assert classify([],roles)==([],[])
    with pytest.raises(ValueError):
        classify([("unknown",a)],roles)


def test_arrival_signed_deltas():
    st = [(90.,50.),(95.,53.)]
    assert placements([0,30,10,6,-1.,8,1.],st)==[(60.,10),(38.,6),(17.,8)]
    with pytest.raises(ValueError):
        placements([0,30,10,6,11.,8,1.],st)
    with pytest.raises(ValueError):
        placements([0,30,10,6,-3.,8,1.],st)
