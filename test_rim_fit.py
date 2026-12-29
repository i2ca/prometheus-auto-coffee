"""Offline checks for the exact threshold names in rim rejection diagnostics."""

import json

import numpy as np
import pytest

from rim_fit import AmbiguousRim, WeakRimEdges, refine
from robot_limits import session_limits


def project(xy):
    return 80 + 1000 * xy


@pytest.mark.parametrize("shadow, rgbd, prefix", [
    (False, True, "shadow_"), (True, False, "shadow_"), (False, False, ""),
])
def test_gap_error_identifies_active_profile_and_alternative(shadow, rgbd, prefix):
    y, x = np.indices((160, 160))
    disk = (np.hypot(x - 80, y - 80) < 35).astype(np.uint8) * 255
    frame = np.repeat(disk[:, :, None], 3, axis=2)
    fit = {}
    with session_limits({"vision": {prefix + "min_score_gap": 1.0}}):
        with pytest.raises(AmbiguousRim) as exc:
            refine(frame, [0, 0], 0.035, project, shadow=shadow, rgbd=rgbd, diagnostics=fit)
    key = f"limits.vision.{prefix}min_score_gap"
    assert fit["failed_limits"] == [key]
    assert fit["gap"] == pytest.approx(fit["score"] - fit["rival_score"])
    assert fit["rival_distance_m"] > fit["min_rival_distance_m"]
    assert f"Failed {key}" in str(exc.value) and "short by" in str(exc.value)
    assert "limits.vision.rival_distance_m" in str(exc.value)
    assert fit["min_gap"] == 1.0
    json.dumps(fit, allow_nan=False)


def test_weak_edges_report_both_failures_before_rival_search():
    fit = {}
    with pytest.raises(WeakRimEdges) as exc:
        refine(np.zeros((160, 160, 3), dtype=np.uint8), [0, 0], 0.035, project,
               rgbd=True, diagnostics=fit)
    assert fit["failed_limits"] == [
        "limits.vision.shadow_min_support", "limits.vision.shadow_min_score",
    ]
    assert all(key in str(exc.value) for key in fit["failed_limits"])
    assert fit["score"] == fit["support"] == 0
    assert "gap" not in fit
    json.dumps(fit, allow_nan=False)
