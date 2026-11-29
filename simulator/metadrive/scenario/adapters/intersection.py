"""Routes for a perpendicular conflict in the native SX block."""

from .base import MetaDriveFamilyAdapter


class IntersectionScenarioAdapter(MetaDriveFamilyAdapter):
    family = "unsignalized_intersection"

    @staticmethod
    def routes(left_turn):
        destination = "2X2" if left_turn else "2X1"
        ego = (
            (">>>", "1S0_0_", 0),
            ("1S0_0_", f"{destination}_0_", 0),
            (f"{destination}_0_", f"{destination}_1_", 0),
        )
        approach, exit_ = ("2X2", "2X0") if left_turn else ("2X0", "2X2")
        cross = (
            (f"-{approach}_1_", f"-{approach}_0_", 0),
            (f"-{approach}_0_", f"{exit_}_0_", 0),
            (f"{exit_}_0_", f"{exit_}_1_", 0),
        )
        return ego, cross
