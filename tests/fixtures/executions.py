"""Shared inputs for tests that build a small native execution bank."""

import hashlib
import json

from controllers.highway.control import Control


class Coast:
    def act(self, world):
        return Control(0.0, 0.0)


def execution_fingerprint(executions):
    records = [
        {"feedback": paid.feedback.to_dict(), "trajectory": paid.trajectory}
        for paid in executions.values()
    ]
    return hashlib.sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()
