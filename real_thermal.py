"""Read both G1 motor thermometers from the Jetson diagnostic panel."""

import http.client
import json
import math
from dataclasses import dataclass
from time import monotonic, time

import numpy as np

from robot_limits import limits

MAX_BYTES = 128 * 1024

_ARM = ("shoulder pitch", "shoulder roll", "shoulder yaw", "elbow",
        "wrist roll", "wrist pitch", "wrist yaw")
# SDK motors 12–28. The two hands are not part of the body temperature stream.
_MOTORS = ("waist yaw", "waist roll", "waist pitch",
           *(f"{side} {joint}" for side in ("left", "right") for joint in _ARM))
_CHANNELS = ("casing", "winding")


@dataclass(frozen=True)
class Temperatures:
    pairs: np.ndarray
    expires: float

    def block(self, averages, now):
        thermal = limits.thermal
        if now >= self.expires:
            return (
                f"Stale motor temperatures. Panel sample expired {now - self.expires:.3f} s ago "
                f"(limits.thermal.max_age_s = {thermal.max_age_s:g} s)."
            )
        cutoffs = (thermal.casing_limit_c, thermal.winding_limit_c)
        measured_hot = self.pairs >= cutoffs
        # The bridge reports the mean of the two channels. Attribute any
        # extra heat to either channel when checking against its cutoff.
        delta = 2 * averages - self.pairs.sum(axis=1)
        mismatch = np.abs(delta) > 2 * thermal.average_error_c
        conservative = self.pairs + delta[:, None]
        estimated_hot = (conservative >= cutoffs) & ~measured_hot
        blocked = mismatch | (measured_hot | estimated_hot).any(axis=1)
        if not blocked.any():
            return ""

        # Capture the triggering values here. The live panel can refresh before
        # the operator sees the stop or the final report is written.
        lines = []
        if mismatch.any() or estimated_hot.any():
            lines.append("Check motor temperatures. The bridge and panel disagree.")
        for i in np.flatnonzero(blocked):
            casing, winding = self.pairs[i]
            difference = delta[i] / 2
            for channel in np.flatnonzero(measured_hot[i]):
                lines.append(f"Joint {i + 12} reached the {_CHANNELS[channel]} limit of "
                             f"{cutoffs[channel]:g} °C.")
            lines.append(
                f"  SDK joint {i + 12} ({_MOTORS[i]}) | bridge mean {averages[i]:g} °C | "
                f"panel mean {(casing + winding) / 2:g} °C\n"
                f"    casing {casing:g} °C | winding {winding:g} °C | "
                f"bridge minus panel {difference:+g} °C"
            )
            if mismatch[i]:
                limit = thermal.average_error_c
                lines.append(
                    f"    limits.thermal.average_error_c | absolute error {abs(difference):g} °C "
                    f"> {limit:g} °C | excess {abs(difference) - limit:.6g} °C"
                )
            for channel, name in enumerate(_CHANNELS):
                if measured_hot[i, channel]:
                    source, value = "measured", self.pairs[i, channel]
                elif estimated_hot[i, channel]:
                    source, value = "conservative estimate", conservative[i, channel]
                else:
                    continue
                limit = cutoffs[channel]
                lines.append(
                    f"    limits.thermal.{name}_limit_c | {source} {value:g} °C "
                    f">= {limit:g} °C | excess {value - limit:.6g} °C"
                )
        return "\n".join(lines)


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
