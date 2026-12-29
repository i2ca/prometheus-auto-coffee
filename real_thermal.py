"""Read both G1 motor thermometers from the Jetson diagnostic panel."""

import http.client
import json
import math
from dataclasses import dataclass
from time import monotonic, time

import numpy as np

# Application cutoffs, not hardware ratings. SDK2 G1 terminations.hpp uses
# temperature[0] for the casing and temperature[1] for the winding.
CASING_WARNING_C = 60.0  # Advisory only, displayed in the operator console.
CASING_LIMIT_C = 75.0
WINDING_LIMIT_C = 90.0
MAX_AGE_S = 1.0
MAX_BYTES = 128 * 1024


@dataclass(frozen=True)
class Temperatures:
    pairs: np.ndarray
    expires: float

    def block(self, averages, now):
        if now >= self.expires:
            return "Stale motor temperatures."
        for channel, limit, name in ((0, CASING_LIMIT_C, "casing"), (1, WINDING_LIMIT_C, "winding")):
            joint = int(self.pairs[:, channel].argmax())
            if self.pairs[joint, channel] >= limit:
                return f"Joint {joint + 12} reached the {name} limit of {limit:g} °C."
        # The two publishers sample at different times. Allow one degree of
        # skew, but attribute any new heat to either channel near a cutoff.
        delta = 2 * averages - self.pairs.sum(axis=1)
        if (np.any(np.abs(delta) > 2) or
                np.any(self.pairs + delta[:, None] >= [CASING_LIMIT_C, WINDING_LIMIT_C])):
            return "Check motor temperatures. The bridge and panel disagree."
        return ""


def parse_temperatures(data):
    age = data["fontes"]["low"]
    stamp = data["agora"]
    if type(age) not in (int, float) or type(stamp) not in (int, float):
        raise ValueError("Missing motor timestamp")
    lag = time() - stamp
    if not (age >= 0 and lag >= -0.10 and age + max(lag, 0) < MAX_AGE_S):
        raise ValueError("Stale motor telemetry or Jetson clock offset")
    expires = monotonic() + MAX_AGE_S - age - max(lag, 0)
    joints = data["corpo"]["juntas"]
    pairs = []
    for i in range(12, 29):
        joint = joints[i]
        pair = joint["temp"]
        if (joint["i"] != i or joint["erro"] != 0 or not isinstance(pair, list)
                or len(pair) != 2 or not all(type(t) in (int, float) and math.isfinite(t)
                                             and t > 0 for t in pair)):
            raise ValueError(f"Invalid thermal telemetry for joint {i}")
        pairs.append(pair)
    return Temperatures(np.array(pairs, float), expires)


def read_temperatures(host):
    connection = http.client.HTTPConnection(host, 8095, timeout=0.5)
    try:
        connection.request("GET", "/estado.json")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Motor temperatures unavailable")
        payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise ValueError("Oversized diagnostic response")
        return parse_temperatures(json.loads(payload))
    finally:
        connection.close()
