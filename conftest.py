"""Synthetic model inputs for offline controller tests."""

import pytest


@pytest.fixture
def pickup_reply():
    """Independent primitive proposal for a 70 mm mug. Never used as a runtime plan."""
    return {
        "decision": "plan",
        "commands": [
            dict(
                op="pose",
                side="right",
                frame="mug",
                seconds=0.9,
                args=[-110, -111, 157, 0, 0, 0, 0, 0.7, 0, 0, 0, 0, 0],
            ),
            dict(op="pose", side="right", frame="mug", seconds=0.9, args=[-110, -101, 83, 0, 0, 0]),
            dict(op="pose", side="right", frame="mug", seconds=0.9, args=[-110, -53, 57, 0, 0, 0]),
            dict(
                op="hand",
                side="right",
                frame="wrist",
                seconds=0.9,
                args=[0, -0.616, -0.924, 1.001, 0.924, 1.001, 0.924],
            ),
            dict(op="shift", side="right", frame="table", seconds=0.9, args=[0, 0, 55]),
            dict(op="hold", side="both", frame="table", seconds=1.0, args=[]),
        ],
    }
