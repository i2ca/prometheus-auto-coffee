"""Read both G1 motor thermometers from the Jetson diagnostic panel."""

import http.client
import json
import math
from dataclasses import dataclass
from time import monotonic, time

import numpy as np

from robot_limits import limits

MAX_BYTES = 128 * 1024


@dataclass(frozen=True)
class Temperatures:
    pairs: np.ndarray
    expires: float

    def block(self, averages, now):
        if now >= self.expires:
            return "Stale motor temperatures."
        thermal = limits.thermal
        cutoffs = (thermal.casing_limit_c, thermal.winding_limit_c)
        for channel, name in enumerate(("casing", "winding")):
            limit = cutoffs[channel]
            joint = int(self.pairs[:, channel].argmax())
            if self.pairs[joint, channel] >= limit:
                return f"Joint {joint + 12} reached the {name} limit of {limit:g} °C."
        # The bridge reports the mean of the two channels. Attribute any
        # extra heat to either channel when checking against its cutoff.
        delta = 2 * averages - self.pairs.sum(axis=1)
        if np.any(np.abs(delta) > 2 * thermal.average_error_c) or np.any(
            self.pairs + delta[:, None] >= cutoffs
        ):
            return "Check motor temperatures. The bridge and panel disagree."
        return ""


def parse_temperatures(data):
    age = data["fontes"]["low"]
    stamp = data["agora"]
    if type(age) not in (int, float) or type(stamp) not in (int, float):
        raise ValueError("Missing motor timestamp")
    lag = time() - stamp
    max_age = limits.thermal.max_age_s
    if not (age >= 0 and lag >= -limits.telemetry.clock_lead_s and age + max(lag, 0) < max_age):
        raise ValueError("Stale motor telemetry or Jetson clock offset")
    expires = monotonic() + max_age - age - max(lag, 0)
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
    connection = http.client.HTTPConnection(host, 8095, timeout=limits.thermal.panel_timeout_s)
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
