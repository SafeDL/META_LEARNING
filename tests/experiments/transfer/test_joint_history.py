import pytest

from controllers.highway.control import Control
from driving_envs.highway.collision_env import execute
from experiments.query import QueryLedger
from experiments.rss import measurement_contract, trajectory_margin
from experiments.scenarios import sample


class Brake:
    def act(self, world):
        return Control(-8, 0)


def ledger(n=8):
    scenes = sample("car_following", n, "new", replicate=3)
    result = QueryLedger(
        scenes, n, lambda s: execute(Brake(), s, duration_s=0.4), joint_feedback=True
    )
    for i in range(n):
        result.query(i, purpose="initial" if i == 0 else "target")
    return result


def test_query_rss_is_derived_only_after_payment_and_records_its_cost():
    paid = ledger(2)
    for record, trajectory in zip(paid.records, paid.trajectories):
        assert record["rss_compute_s"] >= 0
        assert record["feedback"]["rss_contract"] == measurement_contract()
        assert record["feedback"]["trajectory"] == trajectory
        assert (
            record["feedback"]["safety"]["rss_margin"]
            == trajectory_margin(trajectory)["minimum_margin"]
        )
    with pytest.raises(ValueError, match="budget exhausted"):
        paid.query(0, purpose="repeat")
