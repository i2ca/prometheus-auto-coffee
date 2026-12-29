# Physical bench I/O

The current station has a head camera and robot sensors. It can localize the mug, fit the tabletop, measure the right hand's opposing contact and review a lift. The console reports independent left Dex3 telemetry when available. These observations cannot by themselves establish that the stand is bearing the mug, that the heater has shut off, or that liquid has stopped flowing. The current station therefore holds after the first task. See the [operator procedure](real-robot.md) for ending control safely.

## What the camera can establish

During a lift review, the controller compares the visible mug wall in the initial and final RGB-D exposures. It fits the top edge by angular sector relative to the IMU-aligned tabletop. The earlier center serves only as a horizontal search seed. The requested lift distance never supplies a measured height. The console and `report.json` distinguish wrist rise from estimated visible mug rise in `lift_evidence`. Occlusion, a repeated depth frame or an unreliable fit can leave the latter unavailable. This diagnostic cannot authorize release or replace the pressure checks.

During instrumented placement the controller also checks the visible rim against the filter axis, independent support, upright posture, unloaded fingers and wrist withdrawal. A timer cannot establish support.

## Adapter boundary

The [physical adapter](../robot_io.py) can bind a separately commissioned [instrument receiver](../real_bench.py) and the existing [v3 bridge](../real_bridge.py). The application does not install a sensor gateway or change the Jetson launch settings. The gateway and verification of the physical installation are separate work. Neither recorded data nor a simulator run establishes physical readiness.

The v3 bridge multiplexes both Dex3 states on 6002 and both command topics on 6003. Each side has independent freshness tracking. A left state packet cannot refresh the right side. The left command channel must be verified locally because a Jetson launch that locks the left arm can discard these commands while still publishing telemetry. Positioning does not send finger commands. The sequence retains the measured left targets, keeps SDK joint 20 passive and allows manipulation only on the right. Loss of required measurements or a failed transmission trips the stop latch. The bridge provides no atomic multi-topic send.

The optional private commissioning record is `config/local/bench-io.json`. The [profile check](../real_config.py) requires an exact schema, a matching robot host and measured head serial, the passive joint index, and documented hardware verification of the fixed left hold, instruments and sequence. The record's `source` describes a station ID and a local IPC endpoint. It is additional to the camera, contact and bench calibration records. It cannot substitute for a live sample. No commissioning record or permission is supplied by this repository.

## Sensor interface

An independently validated gateway binds a local ZeroMQ PUB endpoint in a station-controlled directory. The receiver subscribes to single-part JSON messages over `ipc://`. The [wire contract and validation](../real_bench.py) require schema `prometheus-bench/1`, the matching `station_id`, a strictly increasing integer `sequence`, an increasing Unix `timestamp` of the oldest required acquisition, and one `sensors` object. The controller checks both receipt and acquisition age under `limits.telemetry.body_age_s` and clock lead under `limits.telemetry.clock_lead_s`. Never relabel a cached sample with the current time.

| Evidence | Signals |
| --- | --- |
| Independent support and posture | `mug_supported`, `filter_supported`, `service_supported`, `mug_upright`, `kettle_upright`, `seated` |
| Heater, switch and flow state | `heating`, `boiled` (automatic cutoff event), `switch_mm`, `drained` |
| Fluid measurements | `water_ml`, `received_ml`, `spilled_ml`, `flow_ml_s` |
| Handle contact | `handle_load`, `handle_force_n`, `handle_fingers_n`, `handle_palm_n` |
| Optional display readings | `temperature_c`, `scale_g` |

Missing, stale, malformed or contradictory required signals cannot authorize a sequence. Only the bridge supplies the hand measurements. The controller omits missing or invalid optional readings and excludes them from motion decisions.

## Timing

The shared controller uses monotonic elapsed time for `limits.process.heat_wait_s` and `limits.process.drain_wait_s`. The initial settings are 270 s and 8 s for the simulated fixture. A shorter model-requested timeout is rejected before dispatch. The controller continues monitoring the stop circuit, servo, hand contact and available evidence throughout the wait. After the dwell, automatic heater cutoff or stopped flow must still be verified independently. A skipped task creates no timed or measured result.
