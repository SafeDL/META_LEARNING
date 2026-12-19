import copy
from dataclasses import replace

import numpy as np
import pytest

from experiments import audit_transfer_targets as module
from experiments.rss import measurement_contract


def test_native_clock_collision_geometry_and_derived_rss_are_measured(native_bank):
    bank = native_bank
    result = module.audit_bank(bank)
    assert result["profile"]["records"] == result["rss"]["measured_records"] == 8
    expected = sum(
        any(frame["collision"] for frame in bank.read_paid(i).trajectory) for i in range(8)
    )
    assert result["profile"]["collisions"] == expected
    assert result["profile"]["noncollision_early_ends"] == 0
    assert result["rss"]["stored_rss_records"] == 0
    assert all(np.isfinite(result["rss"][field]) for field in ("minimum", "maximum", "mean"))


def test_inconsistent_stored_rss_is_not_accepted_as_a_native_response(native_bank):
    bank = copy.deepcopy(native_bank)
    paid = bank.read_paid(0)
    paid.feedback = replace(
        paid.feedback,
        safety=replace(paid.feedback.safety, rss_margin=123456.0),
        rss_contract=measurement_contract(),
    )
    with pytest.raises(ValueError, match="RSS disagrees"):
        module.audit_bank(bank)
