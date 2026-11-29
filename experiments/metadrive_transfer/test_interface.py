import numpy as np
import pytest

from controllers.metadrive.published import (
    LegacyObservation,
    load_visible_policy,
    retained_manifest,
)


def test_default_loader_excludes_screened_policies_and_duplicate_ppo():
    assert set(retained_manifest()["profiles"]) == {
        "md_ppo_expert", "ts2c_bc_teacher", "copo_inter", "ccppo_round"
    }
    for name in ("md_ppo_hist", "md_sac_hist", "md_cpq_hist", "coptidice", "bcql", "bearl"):
        with pytest.raises(ValueError, match="outside the retained"):
            load_visible_policy(name)


def test_old_sensor_layout_preserves_forward_beam_and_lags_applied_action():
    transform = LegacyObservation()
    current = np.zeros(259, dtype=np.float32)
    current[19:] = np.arange(240) / 240
    current[[10, 15]] = [0.25, 0.75]
    current[5:7] = [0.1, 0.9]
    original = current.copy()
    first = transform(current)
    second = transform(np.zeros_like(current))
    np.testing.assert_array_equal(first[19:], current[19 + (-np.arange(240) % 240)])
    np.testing.assert_array_equal(first[[10, 15]], [0.75, 0.25])
    np.testing.assert_array_equal(first[5:7], [0.5, 0.5])
    np.testing.assert_array_equal(second[5:7], current[5:7])
    np.testing.assert_array_equal(current, original)


def test_macro_dqn_preserves_signed_projection(monkeypatch):
    import torch

    from controllers.metadrive import macro_dqn

    shapes = {
        "encoder.main.0": (128, 5, 8, 8), "encoder.main.2": (128, 128, 4, 4),
        "encoder.main.4": (64, 128, 3, 3), "encoder.mid": (64, 28224),
        "head.A.0.0": (64, 64), "head.A.1.0": (5, 64),
        "head.V.0.0": (64, 64), "head.V.1.0": (1, 64),
    }
    weights = {f"{key}.{suffix}": torch.zeros(length)
               for key, shape in shapes.items()
               for suffix, length in (("weight", shape), ("bias", shape[0]))}
    weights["encoder.mid.bias"][0] = -2
    weights["head.A.0.0.weight"][0, 0] = -1
    weights["head.A.1.0.weight"][0, 0] = 1
    monkeypatch.setattr(macro_dqn, "weights", lambda: weights)
    np.testing.assert_allclose(macro_dqn.q_values(np.zeros((200, 200, 5), dtype=np.float32)),
                               [1.6, -0.4, -0.4, -0.4, -0.4])
