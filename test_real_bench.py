"""Bench gateway contract and a local in-process publisher. No hardware."""

import json
from time import monotonic, sleep, time
from uuid import uuid4

import pytest
import zmq

import real_bench as bench
from robot_limits import session_limits


SOURCE = {"station_id": "test-2", "endpoint": "ipc:///run/coffee/bench-test"}


def sample(sequence=1):
    return {
        "schema": "prometheus-bench/1",
        "station_id": "test-2",
        "sequence": sequence,
        "timestamp": time(),
        "sensors": dict(
            seated=True, heating=False, boiled=False, drained=True, filter_supported=False,
            mug_supported=True, service_supported=False, mug_upright=True, kettle_upright=True,
            handle_load=False, temperature_c=23.5, water_ml=700, received_ml=0, spilled_ml=0,
            flow_ml_s=0.0, scale_g=0, switch_mm=0, handle_force_n=0, handle_fingers_n=0,
            handle_palm_n=0,
        ),
    }


def decode(data):
    return bench._decode(json.dumps(data).encode(), "test-2", 1.0)


def test_source_validation_is_offline_and_returns_a_copy(monkeypatch):
    def forbidden(*args):
        pytest.fail("Unexpected socket or file access")

    monkeypatch.setattr(zmq.Context, "socket", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    checked = bench.validate_source(SOURCE)
    assert checked == SOURCE and checked is not SOURCE
    with pytest.raises(RuntimeError, match="Waiting"):
        bench.BenchReceiver(checked).read()


@pytest.mark.parametrize("override", [
    {"station_id": ""}, {"station_id": "test\n"}, {"station_id": "☕"},
    {"station_id": "a" * 65}, {"station_id": False}, {"unexpected": True},
    {"endpoint": None}, {"endpoint": "tcp://localhost:5555"}, {"endpoint": "ipc://relative"},
    {"endpoint": "ipc://@abstract"}, {"endpoint": "ipc:///"}, {"endpoint": "ipc:///run/a/../b"},
    {"endpoint": "ipc:///run/a\x00b"}, {"endpoint": "ipc:////tmp/a"},
    {"endpoint": "ipc:///" + "a" * 107},
])
def test_invalid_source(override):
    with pytest.raises(ValueError):
        bench.BenchReceiver(SOURCE | override)


@pytest.mark.parametrize("override", [
    {"sequence": True}, {"sequence": -1}, {"sequence": 1.0}, {"sequence": 2**63},
    {"timestamp": True}, {"timestamp": 0}, {"timestamp": None}, {"timestamp": float("inf")},
    {"station_id": "other"}, {"schema": "other"}, {"unknown": "metadata"}, {"sensors": []},
])
def test_damaged_envelope(override):
    with pytest.raises(ValueError):
        decode(sample() | override)


def test_reject_missing_duplicate_and_extra_fields():
    message = sample()
    for key in message["sensors"].keys() - {"temperature_c", "scale_g"}:
        incomplete = message["sensors"].copy()
        del incomplete[key]
        with pytest.raises(ValueError, match="sensor fields"):
            decode(message | {"sensors": incomplete})
    for extra in ("left_rad", "command", "object_pose", "checkpoint"):
        with pytest.raises(ValueError, match="sensor fields"):
            decode(message | {"sensors": message["sensors"] | {extra: 0}})
    valid = json.dumps(message)
    duplicate = valid.replace('"seated": true', '"seated": false, "seated": true')
    with pytest.raises(ValueError, match="Duplicate"):
        bench._decode(duplicate.encode(), "test-2", 1)


@pytest.mark.parametrize("change", [
    {"heating": 0}, {"switch_mm": None},
    {"handle_fingers_n": -1}, {"flow_ml_s": float("nan")}, {"received_ml": float("inf")},
    {"water_ml": 1e10}, {"spilled_ml": -1}, {"switch_mm": 999},
    {"filter_supported": True, "mug_supported": False},
    {"service_supported": True, "mug_supported": False},
    {"service_supported": True, "filter_supported": True, "scale_g": 225},
    {"heating": True, "boiled": True}, {"heating": True, "seated": False},
    {"heating": True, "water_ml": 0}, {"heating": True, "kettle_upright": False},
    {"drained": True, "flow_ml_s": 0.01}, {"handle_load": True},
    {"handle_load": True, "handle_force_n": 1.0, "handle_fingers_n": 1.0},
    {"handle_load": True, "handle_force_n": 2.2, "handle_fingers_n": 1, "handle_palm_n": 1},
])
def test_invalid_or_inconsistent_sensor(change):
    data = sample()
    data["sensors"].update(change)
    with pytest.raises(ValueError):
        decode(data)


def test_preserves_live_flow_load_and_support():
    data = sample()
    data["sensors"].update(
        seated=False, handle_load=True, handle_fingers_n=1, handle_palm_n=1.5,
        handle_force_n=2.5, scale_g=130, filter_supported=True, drained=False,
        received_ml=0.001, spilled_ml=0.0001, flow_ml_s=0.001, boiled=True,
    )
    assert decode(data).sensors == data["sensors"]


@pytest.mark.parametrize("value", [
    None, False, "50", [1], {"fault": "offline"}, float("inf"), float("nan"), -1, 1e8,
    {"timestamp": 45, "value": 28}, {"timestamp": 82, "value": 28},
    {"timestamp": None, "value": 28}, {"timestamp": 64, "value": False},
])
def test_invalid_optional_diagnostics_are_omitted(value):
    message = sample()
    message["sensors"].update(filter_supported=True, temperature_c=value, scale_g=value)
    result = decode(message).readings(64)
    assert "temperature_c" not in result and "scale_g" not in result
    assert result["mug_supported"] and result["filter_supported"]


def test_optional_reading_can_expire_before_the_control_sample():
    message = sample() | {"timestamp": 64.0}
    message["sensors"].update(temperature_c={"timestamp": 63.875, "value": 73}, scale_g=110)
    current = decode(message)
    with session_limits({"telemetry": {"body_age_s": 0.25}}):
        assert current.readings(64)["temperature_c"] == 73
        current.check_age(1.125, 64.125)
        result = current.readings(64.125)
    assert "temperature_c" not in result
    assert result["scale_g"] == 110 and not result["filter_supported"]
    assert not result["boiled"]


def test_local_and_source_freshness_are_independent():
    data = decode(sample() | {"timestamp": 64.0})
    with session_limits({"telemetry": {"body_age_s": 0.25, "clock_lead_s": 0.125}}):
        data.check_age(1.125, 63.875)
        data.check_age(1.125, 64.125)
        for now, wall in ((0.9, 64), (1.25, 64), (1.125, 64.25), (1.125, 63.8)):
            with pytest.raises(ValueError, match="Stale"):
                data.check_age(now, wall)


@pytest.fixture
def stream(monkeypatch):
    # Keep the real subscriber and context ownership. Redirect its one IPC
    # connection into process memory before opening any socket.
    address = f"inproc://bench-{uuid4()}"
    connect = zmq.Socket.connect

    def local_only(sock, endpoint):
        if sock.type == zmq.PAIR:
            assert endpoint.startswith("inproc://")
            return connect(sock, endpoint)
        assert endpoint == SOURCE["endpoint"]
        return connect(sock, address)

    monkeypatch.setattr(zmq.Socket, "connect", local_only)
    with zmq.Context.instance().socket(zmq.XPUB) as publisher:
        publisher.setsockopt(zmq.LINGER, 0)
        publisher.bind(address)
        with bench.BenchReceiver(SOURCE) as receiver:
            assert publisher.poll(1500) and publisher.recv() == b"\x01"
            yield receiver, publisher
        assert not receiver._thread.is_alive()


def wait_sample(receiver, temperature=23.5):
    deadline = monotonic() + 1
    while monotonic() < deadline:
        try:
            reading = receiver.read()
        except RuntimeError as exc:
            if "Waiting" not in str(exc):
                raise
        else:
            if reading.get("temperature_c") == temperature:
                return reading
        sleep(0.001)
    pytest.fail("Missing bench sample")


def test_single_reader_returns_isolated_copies_and_closes(stream):
    receiver, publisher = stream
    with pytest.raises(RuntimeError, match="Waiting"):
        receiver.read()
    first = sample()
    publisher.send_json(first)
    reading = wait_sample(receiver)
    assert reading == first["sensors"]
    reading["temperature_c"] = 100
    reading["other"] = 1
    assert receiver.read() == first["sensors"]
    second = sample(3)  # Gaps may occur when PUB discards samples.
    second["sensors"]["temperature_c"] = 25.5
    publisher.send_json(second)
    assert wait_sample(receiver, 25.5) == second["sensors"]
    receiver.close()
    with pytest.raises(RuntimeError, match="closed"):
        receiver.read()
    with pytest.raises(RuntimeError, match="closed"):
        receiver.__enter__()


def test_missing_diagnostics_never_block_or_provide_evidence(stream):
    receiver, publisher = stream
    first = sample()
    del first["sensors"]["scale_g"], first["sensors"]["temperature_c"]
    first["sensors"].update(filter_supported=True, boiled=True)
    publisher.send_json(first)
    assert wait_sample(receiver, None) == first["sensors"]
    second = sample(2)
    second["sensors"].update(temperature_c=98, scale_g=60)
    publisher.send_json(second)
    result = wait_sample(receiver, 98)
    assert result == second["sensors"]
    assert not result["filter_supported"] and not result["boiled"]


@pytest.mark.parametrize("bad", [
    "stale", "future", "repeated", "backwards", "same stamp", "wrong station",
    "missing", "extra", "not json", "multipart", "oversized",
])
def test_invalid_input_latches_before_another_good_frame(stream, bad):
    receiver, publisher = stream
    initial = sample(10)
    publisher.send_json(initial)
    wait_sample(receiver)
    second = sample(11)
    if bad == "stale":
        second["timestamp"] -= 10
    elif bad == "future":
        second["timestamp"] += 10
    elif bad == "repeated":
        second["sequence"] = 10
    elif bad == "backwards":
        second["sequence"] = 9
    elif bad == "same stamp":
        second["timestamp"] = initial["timestamp"]
    elif bad == "wrong station":
        second["station_id"] = "elsewhere"
    elif bad == "missing":
        del second["sensors"]["mug_supported"]
    elif bad == "extra":
        second["sensors"]["tool"] = "unexpected"
    if bad == "not json":
        publisher.send(b"{{")
    elif bad == "multipart":
        publisher.send_multipart([json.dumps(second).encode(), b"extra"])
    elif bad == "oversized":
        publisher.send(b" " * (bench.MAX_BYTES + 1))
    else:
        publisher.send_json(second)
    publisher.send_json(sample(12))
    assert receiver._stop.wait(1)
    with pytest.raises(RuntimeError, match="Bench receiver failed"):
        receiver.read()


def test_lost_heartbeat_expires_without_another_poll(stream):
    receiver, publisher = stream
    publisher.send_json(sample())
    wait_sample(receiver)
    assert receiver._stop.wait(1)
    with pytest.raises(RuntimeError, match="Stale"):
        receiver.read()
