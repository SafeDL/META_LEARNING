from dataclasses import replace

import numpy as np
import pytest

from experiments.domain import Domain
from experiments.failure_metrics import summarize
from experiments.rss import measurement_contract
from experiments.schema import QueryFeedback, SafetyMeasurements, Scenario
from experiments.storage import load_archive, save_archive
from testing_methods.baselines.paired_system_active_evaluation.method import build_proxy
from testing_methods.common.response import ResponseArchive, archive_fingerprints, shared_domain


def domain():
    return Domain(
        {"gap_m": (12, 40), "deceleration_mps2": (2, 6)},
        {"gap_m": 1, "deceleration_mps2": 0.1},
        {},
        {"ego_speed_mps": 50 / 3.6},
    )


def archive(name="a", definition=None):
    scenes = [
        Scenario(str(i), "front_brake", {"gap_m": 12 + 3 * i, "deceleration_mps2": 2 + 0.4 * i})
        for i in range(8)
    ]
    y = np.arange(8) % 3 == 0
    return ResponseArchive(
        name,
        "rule",
        name,
        "history",
        scenes,
        y,
        np.column_stack((np.where(y, 0, 5), np.ones(8))),
        rss_margin=np.where(y, -0.6, 0.3),
        rss_contract=measurement_contract(),
        domain=definition or domain(),
    )


def test_archive_roundtrip_preserves_definition_and_fingerprints_bind_fixed_values_and_order(
    tmp_path,
):
    a = archive()
    path = tmp_path / "archive.npz"
    save_archive(path, a, provenance=a.provenance)
    restored = load_archive(path)
    assert restored.domain.to_dict() == a.domain.to_dict()
    np.testing.assert_array_equal(restored.x, a.x)
    assert archive_fingerprints([restored]) == archive_fingerprints([a])
    fixed = replace(a.domain, fixed_parameters={"ego_speed_mps": 12})
    ordered = replace(a.domain, bounds=dict(reversed(list(a.domain.bounds.items()))))
    for changed in [fixed, ordered]:
        other = replace(a, domain=changed)
        assert archive_fingerprints([other]) != archive_fingerprints([a])
        with pytest.raises(ValueError, match="different parameter definitions"):
            shared_domain([a, other])


def test_history_proxy_uses_its_archive_definition_and_rejects_another_normalizer():
    archives = [archive("a"), archive("b")]
    scenes = archives[0].scenarios
    implicit, record = build_proxy(scenes, archives)
    explicit, _ = build_proxy(scenes, archives, feature_fn=domain().features)
    np.testing.assert_array_equal(implicit, explicit)
    assert record["parameter_definition"] == domain().to_dict()
    changed = replace(domain(), bounds={"gap_m": (10, 45), "deceleration_mps2": (2, 6)})
    with pytest.raises(ValueError, match="Proxy features differ"):
        build_proxy(scenes, archives, feature_fn=changed.features)


def test_metrics_use_registered_free_parameters_and_keep_fixed_parameters_out():
    definition = domain()
    scenes = [
        Scenario(
            str(i),
            "front_brake",
            {name: lo + f * (hi - lo) for name, (lo, hi) in definition.bounds.items()},
        )
        for i, f in enumerate([0, 0.5, 1, 0.25])
    ]
    labels, queries, traces, ledger = [True, True, True, False], [], [], []
    for index in [0, 3, 2, 1]:
        f = QueryFeedback(scenes[index].scenario_id, labels[index], SafetyMeasurements(0, 0), 0)
        queries.append({"index": index, "feedback": f.to_dict()})
        traces.append([{"collision": labels[index]}])
        ledger.append({"index": index, "feedback": f.to_dict(), "status": "complete", "wall_s": 0})
    result = summarize(
        scenes, labels, queries, traces, initial_count=1, query_ledger=ledger, domain=definition
    )
    assert result["unique_collisions"] == 3 and result["collision_recall"] == 1
    assert result["discovery_auc"] == 1.75
    assert result["pair_distance"] == pytest.approx(2 / 3)
    assert result["nearest_neighbor_distance"] == 0.5
