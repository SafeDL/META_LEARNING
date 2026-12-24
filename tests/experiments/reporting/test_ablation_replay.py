"""Keep Stage 3 paired to the same single checkpoint while changing one intervention."""

import pytest

from experiments.comparisons.evaluation import ablation_replay as ablation
from experiments.storage import write_json


def test_greedy_has_only_discovery_tasks():
    assert set(ablation.modes_for("discovery")) == set(ablation.MODES)
    assert set(ablation.modes_for("prediction")) == {"joint_pretrained_collision_online", "joint_frozen"}


@pytest.mark.parametrize(("mode", "intervention"), [
    ("joint_pretrained_collision_online", {"joint_online": False, "lambda_r": 0, "lambda_w": 0}),
    ("joint_greedy", {"ucb": False}),
    ("joint_frozen", {"update_source_weights": False}),
])
def test_paired_run_rejects_changed_prefix_or_extra_intervention(tmp_path, monkeypatch, mode, intervention):
    reference = {k: None for k in ablation.PAIR_IDENTITY}
    reference.update(initial=[2, 4], source_model="base", target_model="base", settings={
        "joint_online": True, "lambda_r": 0.1, "lambda_w": 0.1, "ucb": True,
        "update_source_weights": True, "raw_steps": 10,
    })
    task = ("highway", "scene", "target", 11, mode, "discovery")
    monkeypatch.setattr(ablation.ev, "evaluate_mode", lambda *args, **kwargs: None)
    actual = {**reference, "settings": {**reference["settings"], **intervention}}

    def check():
        write_json(tmp_path / f"{mode}.json.gz", {"specification": actual, "new_physical_calls": 0})
        ablation.paired_run(task, None, None, None, tmp_path, reference)

    check()
    actual["initial"] = [4, 2]
    with pytest.raises(ValueError, match="does not match"):
        check()
    actual["initial"] = reference["initial"]
    actual["settings"]["raw_steps"] = 50
    with pytest.raises(ValueError, match="intervention"):
        check()
