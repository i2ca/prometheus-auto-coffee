"""Nominal capabilities of the full-scene bench, narrowed by each observation."""

from dataclasses import replace

from primitives import Capabilities

COFFEE = Capabilities(
    ("pose", "shift", "hand", "pivot", "hold", "wait_until"),
    ("left", "right"),
    ("table", "mug", "grounds", "switch", "lid", "serve"),
    ("boiled", "drained"),
)

# A 700 ml cold start takes about 268 seconds. Only passive sensor waits
# use this longer timeout. Motion and hold primitives keep their 10 s bound.
INSTRUMENTED = replace(
    COFFEE,
    sides=("right",),
    frames=("table", "mug", "grounds", "switch", "kettle_base", "serve"),
    wait_seconds=360.0,
)
