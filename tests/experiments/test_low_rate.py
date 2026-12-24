import numpy as np

from experiments.low_rate.design import HW, HW_ALT, LEVELS, MD, MD_ALT, draw, feasible, native_key
from experiments.low_rate.highway import MergeWorld


def test_blind_design():
    blocked = set()
    for j, scene in enumerate([HW, HW_ALT, MD, MD_ALT]):
        for i, level in enumerate(LEVELS):
            rows, _ = draw(scene, level, 200, 67001+100*j+i, blocked)
            for row in rows:
                key = native_key(scene, row)
                assert feasible(scene, row) and key not in blocked
                blocked.add(key)
    assert len(blocked) == 4000


def test_merge_start():
    for scene in [HW, HW_ALT]:
        for side in ("left", "right"):
            world = MergeWorld(scene, [side, 25., 42., 5., 15., 1., 30., 4.])
            try:
                assert list(world.actors) == ["ego", "lead", "merge_competitor", "overtake_rear"]
                ego, lead, merge, rear = world.states()
                assert lead.x-ego.x == 47 and ego.x-rear.x == 35
                assert merge.y == (0 if side == "left" else 8) and rear.y == 8-merge.y
                np.testing.assert_array_equal([lead.vx, merge.vx, rear.vx],
                                              [20, 20 if scene == HW else 25, 29])
                assert not world.terminal and world.tick == 0
            finally:
                world.close()


def test_screen_boundaries():
    from experiments.low_rate.design import HW_H
    from experiments.low_rate.screen_gate import classify

    names = HW_H + ["a", "b", "c", "d", "cbf_qp"]
    families = {a:a for a in names}
    rows = {
        a:[dict(collision=i<n, first_collision_s=2. if i<n else None,
                partner="lead" if i<n else None, merged=True, constant_closure=True,
                noncollision_offroad=False, background_contact=False) for i in range(200)]
        for a,n in zip(names,[50,10,0,0,6,19,7,32,3])
    }
    result = classify(rows,HW_H,families,True)
    assert result["passed"] and result["history_union"] == 50
    assert result["core"] == ["a","b","c"] and result["qualified"] == names[4:]
    for i in range(4):
        rows["a"][i]["first_collision_s"] = 1.
    assert classify(rows,HW_H,families,True)["physical_review"] == ["a"]
    rows[HW_H[2]][51].update(collision=True,partner="lead",first_collision_s=2.)
    result = classify(rows,HW_H,families,True)
    assert not result["passed"] and result["history_union"] == 51 and result["direction"] == "open"
