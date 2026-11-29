"""Black-box MetaDrive ADS contract; profiles are runner metadata, never learned input."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class ControllerProfile:
    profile_id: str
    adapter_name: str
    role: str = "target"
    paradigm: str = ""
    venue: str = ""
    checkpoint: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.profile_id or not self.adapter_name:
            raise ValueError("controller profile id and adapter name are required")
        if self.role not in {"history", "target"}:
            raise ValueError(f"unsupported controller role: {self.role!r}")


class SUTAdapter(Protocol):
    name: str

    def reset(self, env: Any, task: Any, config: Mapping[str, Any], seed: int) -> None: ...
    def attach(
        self,
        env: Any,
        vehicle: Any,
        profile: ControllerProfile,
        seed: int,
        speed_limit_mps: float,
        nominal_speed_mps: float,
    ) -> Any: ...
    def observe(self, env: Any, vehicle: Any) -> Mapping[str, Any]: ...
    def step(self, observation: Mapping[str, Any]) -> Any: ...
    def metadata(self, profile: ControllerProfile) -> dict[str, Any]: ...
