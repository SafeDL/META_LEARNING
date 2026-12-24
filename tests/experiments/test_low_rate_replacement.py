import json

import numpy as np
import pytest

from experiments.low_rate import confirmation_design as cd
from experiments.low_rate import replacement_screen as blind
from experiments.low_rate.reactive_storage import normalize


def test_handoff_metadata_round_trip_never_coerces_invalid_values():
    row = dict(trace=[dict(reactive=False),dict(reactive=np.bool_(True))],collision=False)
    assert json.loads(json.dumps(normalize(row)))==dict(trace=[dict(reactive=False),dict(reactive=True)],collision=False)
    with pytest.raises(TypeError):
        normalize(dict(trace=[dict(reactive="False")]))


def test_extension_draw_preserves_original_highway_recipe():
    kind = cd.CUTOUT
    domain = dict(kind=kind,bounds=cd.highway_bounds(kind),quotas=cd.SHARES[kind],
                  categories=["left","right"],fields=["side",*cd.FIELDS[kind]])
    seen = set()
    one = blind.sample(domain,"tight_more",200,17,seen,{})
    assert one==cd.sample(kind,"tight_more",200,17,set(),{})
    two = blind.sample(domain,"tight_more",200,17,seen,{})
    assert not set(map(tuple,one["coordinates"])) & set(map(tuple,two["coordinates"]))
    assert len(seen)==400


def test_no_choice_uses_rates_or_methods_after_admission():
    rows = [dict(scene=str(i),action=action,rank=rank,evidence={str(i):i})
            for i,(action,rank) in enumerate([("replace",[8,6,3]),("diagnose",[6,4,3]),
                ("admit",[3,2,2]),("admit",[3,3,1]),("admit",[3,3,1])])]
    with pytest.raises(ValueError):
        blind.selected(rows[:2])
    best = blind.selected(rows)
    assert best["scene"]=="3" and len(best["evidence"])==5
