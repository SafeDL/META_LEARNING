"""Registry for published MetaDrive ADS adapters and controller profiles."""

from __future__ import annotations

from dataclasses import dataclass, field

from .base import ControllerProfile, SUTAdapter


@dataclass
class SUTRegistry:
    adapters: dict[str, SUTAdapter] = field(default_factory=dict)
    profiles: dict[str, ControllerProfile] = field(default_factory=dict)

    def register_adapter(self, adapter: SUTAdapter) -> None:
        name = str(adapter.name)
        if not name or name in self.adapters:
            raise ValueError(f"duplicate or empty SUT adapter: {name!r}")
        self.adapters[name] = adapter

    def register_profile(self, profile: ControllerProfile) -> None:
        profile.validate()
        if profile.profile_id in self.profiles:
            raise ValueError(f"duplicate SUT profile: {profile.profile_id}")
        if profile.adapter_name not in self.adapters:
            raise ValueError(f"profile references unknown adapter: {profile.adapter_name}")
        self.profiles[profile.profile_id] = profile

    def create(self, profile_id: str) -> tuple[SUTAdapter, ControllerProfile]:
        try:
            profile = self.profiles[profile_id]
            return self.adapters[profile.adapter_name], profile
        except KeyError as error:
            raise ValueError(f"unknown SUT profile: {profile_id}") from error


def default_registry() -> SUTRegistry:
    """Return an empty registry; published MetaDrive ADS adapters register explicitly."""
    return SUTRegistry()
