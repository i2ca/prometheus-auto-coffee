"""Read-only right Dex3 measurements. No camera, motion, rearm or configuration writes."""

import argparse
import ipaddress
import json
from pathlib import Path
from time import monotonic, time_ns

import numpy as np
import zmq

from real_bridge import contact_kpa
from robot_limits import limits


def capture(host, seconds):
    """Open a fresh subscription after each prompt to exclude queued samples."""
    samples, times = [], []
    minimum = limits.contact.channel_min_pa
    with zmq.Context.instance().socket(zmq.SUB) as sock:
        sock.linger = 0
        sock.rcvhwm = 4
        sock.maxmsgsize = 64 * 1024
        sock.subscribe(b"")
        sock.connect(f"tcp://{host}:6002")
        deadline = monotonic() + 5
        while True:
            if monotonic() >= deadline:
                raise RuntimeError("Missing or interrupted right-hand telemetry on port 6002.")
            if not sock.poll(50, zmq.POLLIN):
                continue
            msg = sock.recv_json()
            now = monotonic()
            if msg["topic"] != "rt/dex3/right/state" or msg["data"]["side"] != "right":
                continue
            if now >= deadline:
                raise RuntimeError("Stale right-hand telemetry.")
            if times and now - times[-1] < 0.018:
                continue
            p = np.asarray([pad["pressure"] for pad in msg["data"]["press_sensor_state"]], float)
            if p.shape != (9, 12) or not np.isfinite(p).all():
                raise RuntimeError("Expected nine pads with twelve finite readings each.")
            if samples and np.any((samples[0][:6] > minimum) != (p[:6] > minimum)):
                raise RuntimeError("Active finger channels changed during capture.")
            times.append(now)
            samples.append(p)
            deadline = now + limits.telemetry.hand_age_s
            if now - times[0] >= seconds:
                break
    if len(samples) < seconds * 10:
        raise RuntimeError("Insufficient sampling rate. Discard this recording.")
    return np.asarray(times) - times[0], np.stack(samples)


def measure(host, folder, label, reference=None):
    empty = reference is None
    print(f"Recording {label}…", flush=True)
    contact = limits.contact
    times, raw = capture(host, 10.0 + contact.baseline_window_s if empty else 3.0)
    np.savez_compressed(folder / f"{label}.npz", elapsed_s=times, pressure=raw)
    if empty:
        # Match the pickup controller's unloaded median.
        baseline = times < contact.baseline_window_s
        if np.count_nonzero(baseline) < contact.baseline_samples:
            raise RuntimeError("Too few samples for an unloaded reference.")
        reference = np.median(raw[baseline], axis=0)
        raw = raw[~baseline]
    minimum = contact.channel_min_pa
    if np.any((raw[0, :6] > minimum) != (reference[:6] > minimum)):
        raise RuntimeError("Active channels differ from the unloaded reference.")
    pads = np.stack([contact_kpa(reference, p) for p in raw])
    thumb = pads[:, :2].max(axis=1)
    fingers = pads[:, 2:6].max(axis=1)
    result = dict(
        samples=len(raw),
        channels_per_pad=(reference > minimum).sum(axis=1).tolist(),
        thumb_peak=float(thumb.max()),
        opposing_peak=float(fingers.max()),
        either_peak=float(np.maximum(thumb, fingers).max()),
        both_floor=float(np.minimum(thumb, fingers).min()),
    )
    print(f"{label} · {len(raw)} samples · active channels per pad {result['channels_per_pad']}")
    print(f"Peak thumb {result['thumb_peak']:.4f} kPa · opposing {result['opposing_peak']:.4f} kPa")
    if not empty:
        print(f"Lowest simultaneous contact signal {result['both_floor']:.4f} kPa")
    return reference, result


def candidate(trials):
    """Separate approach noise from sustained opposed contact, reserving one pair."""
    training, check = trials[:-1], trials[-1]
    low = max(t["empty"]["either_peak"] for t in training)
    high = min(t["contact"]["both_floor"] for t in training)
    if high <= low:
        return None
    value = (low + high) / 2
    if not check["empty"]["either_peak"] < value < check["contact"]["both_floor"]:
        return None
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--robot-host", type=ipaddress.IPv4Address, default="192.168.123.164")
    parser.add_argument("--guided", action="store_true",
                        help="Three unloaded/contact pairs under an independent lab procedure")
    args = parser.parse_args(argv)
    folder = Path("runs") / f"dex3-{time_ns()}"
    folder.mkdir(mode=0o700, parents=True)
    print(f"Read only · right Dex3 · {folder}")
    trials = []
    print("Keep the right hand open, unloaded and stationary. Keep clear of the fingers.")
    if args.guided:
        print("Use only with an approved contact fixture and a trained operator. No lifting.")
    try:
        for i in range(1, 4 if args.guided else 2):
            if args.guided:
                input(f"Pair {i}/3 · Press Enter once the unloaded hand is stationary. Ctrl+C cancels. ")
            reference, empty = measure(args.robot_host, folder, f"empty-{i}")
            trial = dict(empty=empty)
            trials.append(trial)
            if args.guided:
                input("Press Enter only after independently confirming stable opposing contact "
                      "on the supported empty mug. Keep hands clear. ")
                _, trial["contact"] = measure(args.robot_host, folder, f"contact-{i}", reference)
        value = candidate(trials) if args.guided else None
        report = dict(trials=trials, candidate_kpa=value, validated=False)
        (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if not args.guided:
            print("Unloaded noise only. No threshold can be inferred from this measurement alone.")
        elif value is None:
            print("No reliable separation. Leave contact_kpa unset.")
        else:
            print(f"Candidate only · {value:.6g} kPa. Requires independent validation before use.")
        print("No settings changed.")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Cancelled. No settings changed.") from None
    except (RuntimeError, ValueError, KeyError, TypeError, OSError, zmq.ZMQError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
