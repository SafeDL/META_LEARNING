from __future__ import annotations

import pytest

from controllers.metadrive import ControllerProfile, SUTRegistry, default_registry


class _DummyAdapter:
    name = "published_dummy"

    def reset(self, env, task, config, seed) -> None:
        del env, task, config, seed

    def attach(self, env, vehicle, profile, seed, speed_limit_mps, nominal_speed_mps):
        del env, vehicle, profile, seed, speed_limit_mps, nominal_speed_mps
        return None

    def observe(self, env, vehicle):
        del env, vehicle
        return {}

    def step(self, observation):
        return observation

    def metadata(self, profile: ControllerProfile) -> dict[str, str]:
        return {"adapter": self.name, "profile": profile.profile_id}


def test_default_registry_has_no_legacy_idm_variants() -> None:
    registry = default_registry()
    assert isinstance(registry, SUTRegistry)
    assert not registry.adapters
    assert not registry.profiles


def test_registry_accepts_published_ads_profiles() -> None:
    registry = default_registry()
    registry.register_adapter(_DummyAdapter())
    profile = ControllerProfile(
        profile_id="md_fisor",
        adapter_name="published_dummy",
        role="target",
        paradigm="feasibility_diffusion",
        venue="ICLR 2024",
    )
    registry.register_profile(profile)
    adapter, resolved = registry.create("md_fisor")
    assert adapter.name == "published_dummy"
    assert resolved == profile
    with pytest.raises(ValueError):
        ControllerProfile("bad", "published_dummy", role="invalid").validate()
