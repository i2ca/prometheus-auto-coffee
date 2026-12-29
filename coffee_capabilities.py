"""Nominal capabilities of the full-scene bench, narrowed by each observation."""

from primitives import Capabilities

COFFEE = Capabilities(
    ("pose", "shift", "hand", "pivot", "hold", "wait_until"),
    ("left", "right"),
    ("table", "mug", "grounds", "switch", "lid", "serve"),
    ("boiled", "drained"),
)
