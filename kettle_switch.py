"""Nominal dimensions of the handle switch on the seated laboratory kettle.

These are fixture dimensions estimated from the scaled handle scan, in meters.
The bench position must still be located in the head image at the start of a run.
"""

from math import cos, radians, sin

KETTLE_YAW_DEG = -120.0
BASE_HEIGHT_M = 0.015
BUTTON_CENTER_M = (0.083, 0.0, 0.214)  # In the kettle frame, before yaw.
BUTTON_RADIUS_M = 0.011
BUTTON_HALF_HEIGHT_M = 0.006
BUTTON_TOP_M = BASE_HEIGHT_M + BUTTON_CENTER_M[2] + BUTTON_HALF_HEIGHT_M
BUTTON_OFFSET_M = (
    BUTTON_CENTER_M[0] * cos(radians(KETTLE_YAW_DEG)),
    BUTTON_CENTER_M[0] * sin(radians(KETTLE_YAW_DEG)),
)
