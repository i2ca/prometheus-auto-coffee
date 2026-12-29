"use strict";

const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const canvas = el("frame");
const context = canvas.getContext("2d");
const views = {
  rgb: {name: "Head camera", path: "frame.jpg"},
  depth: {name: "Head depth", path: "depth.jpg"},
  front: {name: "Front camera", path: "front.jpg"},
};
// Selection is local to this tab. Keep the label and overlays tied to the
// returned image, even on quick clicks or while the front camera starts.
let selectedView = "rgb";
let displayedView = "rgb";
const button = el("init-tasks");
const now = () => performance.now();
const holdPhases = ["holding", "reviewing", "verifying", "observing", "finished"];
const stopPhases = ["latching", "stopped", "blocked"];
const afterMotion = [...stopPhases, ...holdPhases];
const idlePhases = ["idle", "reported", "preview"];
const planningPhases = ["locating", "planning", "deciding", "inspecting"];
const modes = {
  shadow: ["Read only", "good"],
  pose_plan: ["Arm poses and preview", "warn"],
  execute: ["Supervised motion", "warn"],
};
const tones = {
  ready: "good", preview: "good", finished: "good", passed: "good",
  moving: "warn", holding: "warn", reported: "warn", verifying: "warn", blocked: "warn",
  error: "bad", stopped: "bad", rejected: "bad", unconfirmed: "bad", failed: "bad",
};
const firstTask = data => data.current === data.tasks[0]?.id;

let state = null;
let stateAt = -Infinity;
let frameAt = -Infinity;
let cameraError = "";
let lastEvents = "";
let pending = false;
let actionAt = -Infinity;
let stopRequested = false;
let poseSession = null;
let active = null;
let usedPose = null;
let usedInit = null;

async function api(path, body, timeout = 1400) {
  const options = {
    headers: { "X-Station": token },
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(timeout),
  };
  if (body) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
    options.keepalive = path === "stop";
  }
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(data.error || "Station request failed (" + response.status + ")");
    error.declined = response.status === 409;
    throw error;
  }
  return response;
}

function show(id, text, tone = "") {
  const node = el(id);
  if (node.textContent !== text) node.textContent = text;
  node.dataset.tone = tone;
}

function alertOperator(text) {
  show("error", text);
  el("error").hidden = !text;
}

function updateTasks(data) {
  const tasks = data.tasks;
  const enabled = tasks.filter(t => t.status !== "skipped");
  const complete = enabled.filter(t => ["passed", "observed"].includes(t.status)).length;
  show("count", complete + " of " + enabled.length + " complete");
  el("task-progress").max = Math.max(1, enabled.length);
  el("task-progress").value = complete;
  el("tasks").hidden = false;

  // Keep open condition details and keyboard focus stable across sensor updates.
  const list = el("task-list");
  if (list.children.length !== tasks.length) {
    list.replaceChildren(...tasks.map(() => el("task").content.cloneNode(true)));
  }
  tasks.forEach((task, i) => {
    const item = list.children[i];
    if (task.id === data.current) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
    if (item.dataset.status === task.status && item.dataset.id === task.id) return;
    item.dataset.id = task.id;
    item.dataset.status = task.status;
    item.querySelector(".num").textContent = String(task.number).padStart(2, "0");
    item.querySelector(".name").textContent = task.title;
    item.querySelector(".condition").textContent = task.requirement;
    const status = item.querySelector(".status");
    status.textContent = task.status[0].toUpperCase() + task.status.slice(1);
    status.dataset.tone = tones[task.status] || "";
  });
}

let referenceKey = null;
async function updateReference(reference) {
  const key = reference ? String(reference.timestamp) + "/" + reference.final : null;
  if (key === referenceKey) return;
  referenceKey = key;
  const image = el("reference-image");
  el("reference").hidden = true;
  el("reference").open = false;
  if (image.src) URL.revokeObjectURL(image.src);
  image.removeAttribute("src");
  if (!reference) return;
  try {
    const blob = await (await api("reference.jpg")).blob();
    if (key !== referenceKey) return;
    const time = new Date(reference.timestamp * 1000).toLocaleTimeString();
    const label = reference.final ? "End of motion" : "Task 1 · Image selected for GPT";
    show("reference-label", label + " · " + time + " · Still image");
    image.src = URL.createObjectURL(blob);
    el("reference").hidden = false;
  } catch {
    // A still is optional. It must never replace or qualify the live feed.
    if (key === referenceKey) referenceKey = null;
  }
}

function nextView() {
  const options = state?.camera.views || ["rgb"];
  return options[(options.indexOf(selectedView) + 1) % options.length];
}

function cycleCamera() {
  if (!live()) return;
  selectedView = nextView();
}

// The native button also dispatches a click here on Enter or Space.
el("camera-bar").addEventListener("click", cycleCamera);
el("viewer").addEventListener("click", cycleCamera);

function updateCamera(connected) {
  const camera = state?.camera;
  const options = camera?.views || ["rgb"];
  if (!options.includes(selectedView)) selectedView = "rgb";
  const canCycle = connected && options.length > 1;
  const label = "Switch to " + views[nextView()].name.toLowerCase();
  el("next-view").hidden = !canCycle;
  el("next-view").setAttribute("aria-label", label);
  for (const id of ["viewer", "camera-bar"]) {
    if (canCycle) el(id).title = label;
    else el(id).removeAttribute("title");
  }
  const index = Math.max(0, options.indexOf(displayedView));
  show("view-count", (index + 1) + " / " + options.length);
  show("view-name", views[displayedView].name);
  show("sensor", displayedView === "front" ? "Observer" : camera?.sensor || "");
  canvas.setAttribute("aria-label", views[displayedView].name);
  el("depth-key").hidden = !connected || displayedView !== "depth";
  if (!el("depth-key").hidden) {
    const [near, far] = camera.depth_range_mm;
    show("near", "Near " + (near / 1000).toFixed(2) + " m");
    show("far", "Far " + (far / 1000).toFixed(2) + " m");
  }
  el("view-note").hidden = !connected || displayedView !== "rgb" || displayedView === selectedView;
  if (!el("view-note").hidden) {
    show("view-note", "Waiting for " + views[selectedView].name.toLowerCase() + "…");
  }
  if (connected) updatePlacement(state);
  else el("placement").hidden = true;
}

function placementView(data) {
  return displayedView === "rgb" && data.running && data.camera.ok && data.bridge.ok ?
    data.placement : null;
}

function updatePlacement(data) {
  const p = placementView(data);
  el("placement").hidden = !p;
  if (!p) return;
  const xy = values => values.map(n => n.toFixed(1)).join(", ");
  show("placement-target", "Target X, Y (" + xy(p.target_xy_mm) + ") mm · Margin " +
    p.margin_mm.toFixed(1) + " mm");
  if (data.phase === "moving") {
    show("placement-error", "Moving · Checking alignment at the next observation");
  } else if (!p.mug_uv) {
    show("placement-error", p.reason);
  } else {
    show("placement-error", "Last rim offset " + p.error_mm.toFixed(1) +
      " mm · ΔX, ΔY (" + xy(p.error_xy_mm) + ") mm", p.centered ? "" : "warn");
  }
}

function updateReadings(data) {
  const showingMug = firstTask(data);
  const target = showingMug && data.target?.uv ? data.target : null;
  const bridge = data.bridge;
  el("readings").hidden = !showingMug || (!data.task_controls && !target);
  el("recording").hidden = !data.recording;
  const issues = data.planning_issues || [];
  updateReference(data.reference);
  const note = [issues.length ? "Planning blocked. " +
    issues.join(". ") + "." : "", ...(data.pickup_notes || [])]
    .filter(Boolean).join(" ");
  show("planning-issues", note);
  el("planning-issues").hidden = !showingMug || !note;
  show("pixel", target ? target.uv.map(Math.round).join(", ") + " px" : "—");
  show("confidence", target ? Math.round(100 * target.confidence) + "%" : "—");
  show("position", target?.xyz_m ? target.xyz_m.map(n => Math.round(n * 1000)).join(", ") + " mm" : "—");
  const fit = target?.rim_fit;
  el("rim-fit").hidden = !fit;
  if (fit) {
    show("rim-fit", (fit.shadow ? "Preview only · " : "") +
      "Rim visible " + Math.round(100 * fit.support) + "% · Fit " + fit.score.toFixed(3) +
      " (min " + fit.min_score.toFixed(2) + ") · Gap to alternative center " +
      fit.gap.toFixed(3) + " (min " + fit.min_gap.toFixed(2) + ")");
  }
  const depth = showingMug ? data.depth_check : null;
  el("depth-check").hidden = !depth;
  if (depth) {
    const surface = depth.surface;
    const details = [];
    if (depth.error) details.push(depth.error);
    const wall = depth.wall_fit;
    if (wall) {
      details.push("Wall arc " + wall.arc_deg.toFixed(1) + "° (min " + wall.min_arc_deg + "°)");
      details.push("Occupied sectors " + wall.occupied_bins + "/" + wall.samples_per_bin.length +
        " (min " + wall.min_occupied_bins + ")");
      details.push("Wall RMS " + wall.residual_mm.toFixed(3) + " mm (max " + wall.max_rms_mm + " mm)");
    }
    // Local pelvis-frame Z can differ from the independent vertical measurement.
    if (Number.isFinite(surface?.level_z_m)) {
      details.push("Table Z at mug (D435i + IMU, pelvis frame) " + (surface.level_z_m * 1000).toFixed(1) + " mm");
    }
    if (Number.isFinite(surface?.z_m)) {
      details.push("Optical plane Z before alignment " + (surface.z_m * 1000).toFixed(1) + " mm");
    }
    if (Number.isFinite(surface?.tilt_difference_deg)) {
      details.push("IMU correction " + surface.tilt_difference_deg.toFixed(1) + "°");
    }
    if (Number.isFinite(depth.delta_mm)) {
      details.push("Wall fit XY difference from RGB " + depth.delta_mm.toFixed(1) +
        " mm (limit " + depth.limit_mm + " mm)");
    }
    if (Number.isFinite(depth.nearby_z_mm)) details.push("Nearby surface Z " + Math.round(depth.nearby_z_mm) + " mm");
    if (Number.isFinite(depth.local_table_mm)) details.push("Local surface Z " + depth.local_table_mm.toFixed(1) + " mm");
    if (Number.isFinite(depth.table_delta_mm)) {
      details.push("Local surface minus optical plane " + depth.table_delta_mm.toFixed(1) + " mm");
    }
    if (depth.surface_issue) details.push("Local surface unavailable (" + depth.surface_issue + ")");
    if (Number.isFinite(depth.surface_sectors)) details.push("Surface sectors " + depth.surface_sectors + "/16");
    if (surface?.tilt_difference_deg > 2) details.push("Verify table level and camera mount.");
    show("depth-check", details.join(" · ") || "Table estimate unavailable",
         depth.error || !surface || depth.delta_mm > depth.limit_mm || surface.tilt_difference_deg > 2 ? "warn" : "");
  }
  show("robot", data.robot);
  show("bridge", bridge.ok ? bridge.mode || "Online" : "Offline", bridge.ok ? "good" : "bad");
  const hasLeft = Array.isArray(bridge.left_rad) && bridge.left_rad.length === 7;
  el("left-hand-row").hidden = !("left_rad" in bridge);
  show("left-hand", hasLeft ? "Live" : "Unavailable", hasLeft ? "good" : "warn");
  el("bench-status-row").hidden = !bridge.bench_status;
  show("bench-status", bridge.bench_status || "—", bridge.bench_status === "Live" ? "good" : "warn");
  const start = bridge.start_issues;
  const checkingStart = showingMug && !data.running && data.task_controls && idlePhases.includes(data.phase);
  el("start-row").hidden = !checkingStart;
  show("start-pose", ({rest: "Rest", initial: "Initial", other: "Other"})[bridge.right_pose] ||
    "Unavailable", start && !start.length ? "good" : "warn");
  el("start-details").hidden = el("start-row").hidden || !start?.length;
  show("start-details", start?.join(" · ") || "", "warn");
  const readings = bridge.pickup_start;
  el("shoulder-row").hidden = el("finger-row").hidden = !readings || !checkingStart;
  if (readings) {
    const {shoulder_error_rad: pitch, shoulder_limit_rad: maxPitch,
           finger_speed_rad_s: speed, finger_limit_rad_s: maxSpeed} = readings;
    show("shoulder-error", pitch.toFixed(4) + " / " + maxPitch.toFixed(3) + " rad",
         pitch > maxPitch ? "warn" : "");
    show("finger-speed", speed.toFixed(4) + " / " + maxSpeed.toFixed(3) + " rad/s",
         speed > maxSpeed ? "warn" : "");
  }
  const tilt = bridge.base_tilt;
  el("tilt-row").hidden = !tilt;
  if (tilt) show("base-tilt", tilt.peak.toFixed(4) + " / " + tilt.limit.toFixed(3) + " rad",
                 tilt.peak > tilt.limit ? "bad" : "");
  const panicKnown = bridge.ok && typeof bridge.panic === "boolean";
  show("panic", !panicKnown ? "—" : bridge.panic ? "Tripped" : !bridge.gpio_ok ? "Check GPIO" : "Clear",
       !panicKnown ? "" : bridge.panic || !bridge.gpio_ok ? "bad" : "good");
  show("reason", bridge.reason || "");
  el("reason").hidden = !bridge.reason;
  show("temperature", Number.isFinite(bridge.temperature) ? bridge.temperature.toFixed(1) + " °C" : "—");
  for (const channel of ["casing", "winding"]) {
    const value = bridge[channel];
    el(channel + "-row").hidden = !value;
    if (value) show(channel, value.peak.toFixed(1) + " / " + value.limit + " °C",
                    value.peak >= value.limit ? "bad" : value.peak >= value.warning ? "warn" : "");
  }
  el("thermometers").hidden = !bridge.motor_temperatures_c;
  if (bridge.motor_temperatures_c && el("thermometers").open) {
    const arm = ["shoulder pitch", "shoulder roll", "shoulder yaw", "elbow",
                 "wrist roll", "wrist pitch", "wrist yaw"];
    const joints = ["Waist yaw", "Waist roll", "Waist pitch",
                    ...arm.map(label => "L. " + label), ...arm.map(label => "R. " + label)];
    const rows = bridge.motor_temperatures_c.map((pair, index) => {
      const row = document.createElement("tr");
      const joint = document.createElement("th");
      joint.textContent = String(12 + index) + " · " + joints[index];
      row.append(joint);
      pair.forEach((value, channel) => {
        const cell = document.createElement("td");
        const reading = channel === 0 ? bridge.casing : bridge.winding;
        cell.textContent = value.toFixed(1);
        cell.dataset.tone = value >= reading.limit ? "bad" : value >= reading.warning ? "warn" : "";
        row.append(cell);
      });
      return row;
    });
    el("motors").replaceChildren(...rows);
  }
  el("thermal-block").hidden = !bridge.thermal_block;
  show("thermal-block", bridge.thermal_block || "");
  const pads = bridge.contact_kpa || (data.phase === "moving" && data.contact_kpa);
  show("contact", pads ? pads.map(v => v.toFixed(1)).join(" / ") + " kPa" : "—");
  const lift = data.lift_evidence;
  el("lift-evidence").hidden = !lift;
  if (lift) {
    const readings = [];
    if (Number.isFinite(lift.wrist_rise_mm)) readings.push("Wrist rise " + lift.wrist_rise_mm + " mm");
    if (Number.isFinite(lift.visible_rise_mm)) readings.push("Visible mug rise " + lift.visible_rise_mm + " mm");
    if (lift.unavailable) readings.push("Mug height unavailable · " + lift.unavailable);
    show("lift-evidence", readings.join(" · "), lift.unavailable ? "warn" : "");
  }
  el("close-height").hidden = !showingMug || !Number.isFinite(data.close_target_mm);
  if (Number.isFinite(data.close_target_mm)) {
    const h = data.close_heights;
    const p = data.planned_heights;
    show("close-height", "Above estimated table · Wrist target at closure " + data.close_target_mm +
      " mm" + (p ? " · Planned index / middle bases " + p.index_base_mm + " / " + p.middle_base_mm +
      " mm" : "") + (h ? " · From joints before closure · Wrist " + h.wrist_mm +
      " mm · Index base " + h.index_base_mm + " mm · Middle base " + h.middle_base_mm + " mm" : ""));
  }
  el("motion").hidden = !data.running || !(data.step || data.duration_s);
  show("step", data.step || (data.duration_s ? "Planned duration" : "No motion plan"));
  show("duration", data.duration_s ? data.duration_s.toFixed(1) + " s" : "");
  if (Number.isFinite(data.progress)) el("progress").value = data.progress;
  else el("progress").removeAttribute("value");

  const events = (data.events || []).slice(-6).reverse();
  const signature = JSON.stringify(events);
  if (lastEvents === signature) return;
  lastEvents = signature;
  el("events").replaceChildren(...events.map(entry => {
    const item = document.createElement("li");
    const time = document.createElement("time");
    time.textContent = entry.time;
    item.append(time, document.createTextNode(entry.message));
    return item;
  }));
  el("history").hidden = !events.length;
}

function updateReview(data) {
  const review = firstTask(data) ? data.astra_review : null;
  el("guide-notice").hidden = !data.task_controls || !data.guide_enabled || afterMotion.includes(data.phase);
  show("guide-notice", data.guide_status ||
    "Astra checks a new image and joint readings during approach. If approval is missing, the trial stops before the fingers close.");
  el("review-notice").hidden = !(data.task_controls && data.review_enabled && data.mode === "execute") ||
    afterMotion.includes(data.phase);
  el("astra-review").hidden = !review;
  if (!review) return;
  const [result, tone] = review.outcome === "lift_observed" ? ["Lift observed", "good"] :
    review.outcome === "no_lift" ? ["No lift observed", "bad"] : ["Uncertain", "warn"];
  show("review-result", result, tone);
  show("review-reason", review.reason || "");
}

function thinkingLabel(seconds) {
  const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
  const remainder = String(Math.floor(seconds % 60)).padStart(2, "0");
  return "Thinking · " + minutes + ":" + remainder;
}

function updatePoses(data) {
  const enabled = data.poses_enabled && !active && !data.running && !stopPhases.includes(data.phase);
  el("pose-controls").hidden = !enabled;
  if (!enabled) return;
  const holding = data.pose_holding;
  const moving = data.pose_lease && !holding && data.phase === "moving";
  const pose = {rest: "Rest", initial: "Initial", other: "Other"}[data.bridge.right_pose];
  const label = moving ? "Moving" : holding && pose ? "Holding · " + pose : pose || "Unavailable";
  show("pose-status", label, moving || holding || data.bridge.right_pose === "other" ? "warn" : pose ? "good" : "");
  el("pose-motion").hidden = !moving;
  if (moving) {
    const progress = data.progress || 0;
    show("pose-step", data.step || "Moving both arms");
    el("pose-progress").value = progress;
    show("pose-percent", Math.round(progress * 100) + "%");
  }
  const supervise = "Keep this tab open. Escape requests a stop when the console has focus.";
  let note = "Both hands pass beside the pelvis. The controller holds the arms in position. " + supervise;
  if (data.pose_lease && poseSession?.challenge !== data.pose_lease) {
    note = "This tab cannot supervise the current movement. Check the robot and the stop locally.";
  } else if (moving || holding) {
    note = (holding && data.pose_block ? data.pose_block + " " : "") + supervise;
  } else if (data.pose_block) {
    note = data.pose_block;
  }
  if (data.bridge.right_pose === "rest" && data.pose_challenge && !moving) {
    note = "Verify both hands are open and empty before moving. A closed right hand can block the return to rest. " + note;
  }
  show("pose-note", note);
}

function updateTask(data) {
  const [mode, tone] = modes[data.mode];
  document.body.dataset.mode = data.mode;
  const task = data.tasks.find(t => t.id === data.current);
  const enabled = data.tasks.filter(t => t.status !== "skipped");
  const completed = enabled.length && enabled.every(t => ["passed", "observed"].includes(t.status));
  show("task-kind", task ? "Task " + String(task.number).padStart(2, "0") : "Coffee workflow");
  show("task-name", task?.title || (completed ? "Sequence complete" : "Task overview"));
  const holding = data.holding || (data.running && data.pose_holding);
  const activeLabel = data.phase === "moving" ? "Active control" : "Active hold";
  show("mode", data.backend.toUpperCase() + " · " + (holding ? activeLabel : mode),
       holding ? "warn" : tone);
  el("hold-notice").hidden = !holding;
  if (holding) {
    const owner = data.holding ? active && active.challenge === data.challenge :
      poseSession && poseSession.challenge === data.pose_lease;
    show("hold-owner", owner ? "Continue supervising and keep this tab open." :
      "This tab cannot supervise the hold. Check the robot and stop circuit locally.");
  }
  if (Number.isFinite(data.decision_s)) {
    show("phase", thinkingLabel(data.decision_s), "thinking");
  } else {
    show("phase", data.phase[0].toUpperCase() + data.phase.slice(1), tones[data.phase] || "");
  }
  show("message", data.message);
  const sensors = data.instruments;
  el("bench-readings").hidden = !sensors || !data.running;
  if (sensors) {
    const heater = sensors.heating ? "Heating" : sensors.boiled ? "Cutoff reached" : "Heater off";
    const readings = [heater];
    if (Number.isFinite(sensors.temperature_c)) readings.push(sensors.temperature_c.toFixed(1) + " °C");
    if (Number.isFinite(sensors.scale_g)) readings.push(sensors.scale_g.toFixed(1) + " g");
    if (Number.isFinite(sensors.received_ml)) readings.push(Math.round(sensors.received_ml) + " mL in mug");
    show("bench-readings", readings.join(" · "));
  }
  const motionEnabled = data.stop_pending || data.poses_enabled || data.mode === "execute" ||
    data.pose_lease || data.holding || active || poseSession;
  el("stop").hidden = !motionEnabled && !data.running && !data.current;
  show("stop-label", motionEnabled ? "Stop robot" : "Stop workflow");
  updatePoses(data);
  updateReview(data);

  // One action authorizes the selected sequence. Its scope comes from the session.
  el("controls").hidden = !!data.running || !data.current || stopPhases.includes(data.phase);
  const source = data.mode === "execute" ?
    "Run the enabled tasks in order. Motion starts automatically after planning. Keep this tab open." :
    "Check a checkpoint or preview the first pickup plan. Task motion is disabled.";
  show("source", [source, data.sequence_notice, "Astra may receive head images and robot feedback."]
    .filter(Boolean).join(" "));
  const block = data.init_block || (data.mode === "execute" && firstTask(data) &&
    data.bridge.right_pose === "rest" ? "Move to the initial pose before starting the sequence." : "");
  show("init-block", block);
  el("init-block").hidden = !block;
}

// The orange seed belongs to the upper filter rim. The cyan axis runs
// through the desired mug rim center to the center of the support below.
function drawPlacement(p, moving) {
  context.save();
  const stroke = color => {
    context.lineWidth = 4;
    context.strokeStyle = "#0c2438";
    context.stroke();
    context.lineWidth = 2;
    context.strokeStyle = color;
    context.stroke();
  };
  const cyan = "#56e5ff";
  context.setLineDash([3, 5]);
  context.beginPath();
  context.moveTo(...p.filter_uv);
  context.lineTo(...p.base_uv);
  stroke(cyan);
  context.setLineDash([]);
  context.beginPath();
  context.arc(...p.base_uv, 4, 0, Math.PI * 2);
  stroke(cyan);
  const [u, v] = p.astra_uv;
  context.beginPath();
  context.moveTo(u, v - 7);
  context.lineTo(u + 7, v);
  context.lineTo(u, v + 7);
  context.lineTo(u - 7, v);
  context.closePath();
  stroke("#ffb454");
  const [x, y] = p.target_uv;
  context.beginPath();
  context.arc(x, y, 11, 0, Math.PI * 2);
  context.moveTo(x - 17, y);
  context.lineTo(x + 17, y);
  context.moveTo(x, y - 17);
  context.lineTo(x, y + 17);
  stroke(cyan);
  if (p.mug_uv && !moving) {
    context.beginPath();
    context.arc(...p.mug_uv, 3.5, 0, Math.PI * 2);
    context.fillStyle = "#70ffac";
    context.fill();
    context.strokeStyle = "#0c2438";
    context.stroke();
  }
  context.restore();
}

// Draw in sensor pixels. CSS scales the image and marker together.
function drawFrame(bitmap) {
  context.drawImage(bitmap, 0, 0);
  if (displayedView !== "rgb") return;
  const placement = state && placementView(state);
  if (placement) return drawPlacement(placement, state.phase === "moving");
  if (!state || !firstTask(state) || !state.target?.uv || ["moving", "locating", ...afterMotion].includes(state.phase)) return;
  const [x, y] = state.target.uv;
  context.save();
  context.translate(x, y);
  context.beginPath();
  context.arc(0, 0, 15, 0, Math.PI * 2);
  for (let i = 0; i < 4; i++) {
    context.moveTo(0, 8);
    context.lineTo(0, 23);
    context.rotate(Math.PI / 2);
  }
  context.lineWidth = 5;
  context.strokeStyle = "#0c2438";
  context.stroke();
  context.lineWidth = 2;
  context.strokeStyle = "#58ffce";
  context.stroke();
  context.fillStyle = "#06362e";
  context.fillRect(-3, -3, 6, 6);
  context.fillStyle = "#58ffce";
  context.fillRect(-2, -2, 4, 4);
  context.restore();
}

const currentState = () => !!state && now() - stateAt < state.control_limits.state_age_ms;
const live = () => currentState() && state.camera.ok && now() - frameAt < state.control_limits.frame_age_ms;
const healthy = () => live() && state.bridge.ok && state.bridge.ready &&
  state.bridge.panic === false;
// Only the initiating page owns each lease. Never recover it from a snapshot.
const ownsHold = () => !state.pose_lease ? !poseSession :
  state.pose_holding && poseSession?.challenge === state.pose_lease;
// Focus is required to issue a new action, never to continue an accepted one.
const available = () => live() && !document.hidden && document.hasFocus() && stateAt >= actionAt && !stopRequested &&
  !pending && !active && !state.running && ownsHold();

const canInit = () => available() && state.current && state.init_token &&
  state.init_token !== usedInit && !state.init_block && !stopPhases.includes(state.phase) &&
  (state.mode !== "execute" || (healthy() && state.bridge.right_pose === "initial"));
const poseReady = () => available() && healthy() && state.poses_enabled &&
  idlePhases.includes(state.phase) && state.pose_challenge && state.pose_challenge !== usedPose;

function refresh() {
  const fresh = currentState();
  const connected = live();
  // A poll already in flight at dispatch can still report the previous state.
  // Continue supervising during that interval, enforcing ownership on fresh polls.
  const ownsTasks = active && fresh && state.running && state.mode === "execute" &&
    state.challenge === active.challenge;
  if (poseSession) {
    const lease = fresh && state.pose_lease;
    if (fresh && !lease && (ownsTasks || stopPhases.includes(state.phase))) {
      clearPose();
    } else if (!healthy() || (lease && lease !== poseSession.challenge) ||
               (poseSession.observed && !lease)) {
      stopMotion();
    } else if (lease) {
      poseSession.observed = true;
    }
  }
  // Planning, servo holds and task boundaries all renew the same heartbeat.
  if (active && fresh && stateAt >= active.acceptedAt && !ownsTasks) {
    if (!state.running && !state.holding && !state.challenge && stopPhases.includes(state.phase)) {
      clearSession();
    } else {
      stopMotion();
    }
  }
  if (active && !healthy()) stopMotion();
  if (!fresh && state) {
    state = null;
    el("hold-notice").hidden = true;
    show("mode", "Disconnected", "bad");
    show("phase", "Disconnected", "bad");
    show("message", "Station data unavailable. Check the robot and the physical stop.");
    for (const id of ["pixel", "confidence", "position", "bridge", "panic", "temperature", "contact", "step"]) {
      show(id, "—");
    }
    el("reason").hidden = true;
    el("start-row").hidden = el("start-details").hidden = el("tilt-row").hidden = true;
    el("rim-fit").hidden = el("depth-check").hidden = true;
    el("astra-review").hidden = el("shoulder-row").hidden = el("finger-row").hidden = true;
    el("casing-row").hidden = el("winding-row").hidden = el("thermal-block").hidden = true;
    el("left-hand-row").hidden = el("bench-status-row").hidden = true;
    el("planning-issues").hidden = el("close-height").hidden = true;
    el("tasks").hidden = el("recording").hidden = true;
    el("controls").hidden = el("pose-controls").hidden = true;
    lastEvents = "";
    el("progress").value = 0;
    show("duration", "");
  }
  if (!connected && !canvas.hidden) context.clearRect(0, 0, canvas.width, canvas.height);
  canvas.hidden = !connected;
  el("offline").hidden = connected;
  updateCamera(connected);
  if (!connected) {
    show("camera-message", !fresh ? "Waiting for station data" :
         state.camera.error || cameraError || "Waiting for a fresh image");
  }
  show("feed", connected ? "Live" : "Offline", connected ? "good" : "bad");
  const ageLabel = displayedView === "front" ? "Head " : "";
  show("age", connected && Number.isFinite(state.camera.age_ms) ?
    ageLabel + state.camera.age_ms + " ms" : "");
  const canMove = poseReady();
  el("rest-pose").disabled = !canMove || state.bridge.right_pose !== "initial";
  el("initial-pose").disabled = !canMove || state.bridge.right_pose !== "rest";
  button.disabled = !canInit();
}

function clearSession() {
  active = null;
  button.disabled = true;
}

function clearPose() {
  poseSession = null;
}

function stopMotion(force = false) {
  if (!active && !poseSession && !force) return;
  stopRequested = true;
  clearSession();
  clearPose();
  const warning = "Stop not confirmed. Use the physical stop. ";
  api("stop", {}).catch(err => alertOperator(warning + err.message));
}

// Only an acknowledged request can start renewing its own lease. Keep the
// posture heartbeat running until the task servo takes over the arm stream.
function heartbeat(session, endpoint) {
  if (!healthy()) return stopMotion();
  api(endpoint, {challenge: session.challenge}, state.control_limits.request_timeout_ms)
    .catch(err => {
      if (session !== active && session !== poseSession) return;
      stopMotion();
      alertOperator(err.message);
    });
}

button.addEventListener("click", async () => {
  if (button.disabled || !canInit()) return;
  const challenge = state.init_token;
  const session = state.mode === "execute" ? {challenge, acceptedAt: Infinity} : null;
  usedInit = challenge;
  pending = true;
  active = session;
  alertOperator("");
  refresh();
  try {
    await api("init-tasks", {challenge}, state.control_limits.request_timeout_ms);
    if (session && active === session) {
      session.acceptedAt = now();
      heartbeat(session, "heartbeat");
    }
  } catch (err) {
    if (active !== session || stopRequested) return;
    if (err.declined) {
      // A rejected command never started a sequence. Keep any pose hold.
      clearSession();
      usedInit = null;
    } else if (session || poseSession) {
      stopMotion();
    }
    alertOperator(err.message);
  } finally {
    actionAt = now();
    pending = false;
    refresh();
  }
});

window.addEventListener("pagehide", () => stopMotion());
document.addEventListener("freeze", () => stopMotion());
window.addEventListener("focus", refresh);
el("stop").addEventListener("pointerdown", () => stopMotion(true));
el("stop").addEventListener("click", event => { if (!event.detail) stopMotion(true); });
window.addEventListener("keydown", event => {
  if (event.key === "Escape" && !el("stop").hidden && !event.repeat) stopMotion(true);
});
async function requestPose(path) {
  if (!poseReady() || el(path).disabled) return;
  const challenge = state.pose_challenge;
  const first = !poseSession;
  // Each click uses a fresh command token. The hold retains the first lease.
  if (first) poseSession = {challenge, observed: false, acceptedAt: Infinity};
  const session = poseSession;
  usedPose = challenge;
  pending = true;
  alertOperator("");
  refresh();
  try {
    await api(path, {challenge}, state.control_limits.request_timeout_ms);
    if (first && poseSession === session) {
      session.acceptedAt = now();
      heartbeat(session, "pose-heartbeat");
    }
  } catch (err) {
    if (poseSession !== session) return;
    if (!err.declined) stopMotion();
    else if (first) clearPose();
    alertOperator(err.message);
  } finally {
    actionAt = now();
    pending = false;
    refresh();
  }
}
for (const path of ["initial-pose", "rest-pose"]) {
  el(path).addEventListener("click", () => requestPose(path));
}

let pollingState = false;
async function pollState() {
  const started = now();
  const interval = poseSession || active || [...planningPhases, "moving", "reviewing"].includes(state?.phase) ? 100 : 250;
  if (pollingState || started - stateAt < interval) return;
  pollingState = true;
  try {
    const response = await api("state");
    const data = await response.json();
    updateTask(data);
    updateTasks(data);
    updateReadings(data);
    state = data;
    stateAt = started;
  } catch (err) {
    stopMotion();
    stateAt = -Infinity;
    refresh();
    show("phase", stopRequested ? "Stop requested" : "Disconnected", "bad");
    show("message", stopRequested ?
      "Connection closed after the stop request. Check the stop latch locally." : err.message);
  } finally {
    pollingState = false;
  }
  refresh();
  // Renew only after a fresh state response and the frame and ownership
  // checks in refresh(). A late response cannot adopt another tab's lease.
  if (poseSession && stateAt >= poseSession.acceptedAt) heartbeat(poseSession, "pose-heartbeat");
  if (active && stateAt >= active.acceptedAt) heartbeat(active, "heartbeat");
}

async function pollCamera() {
  pollState();
  const started = now();
  try {
    const response = await api(views[selectedView].path);
    const bitmap = await createImageBitmap(await response.blob());
    try {
      if (bitmap.width !== canvas.width || bitmap.height !== canvas.height) {
        throw new Error("Unexpected image size");
      }
      displayedView = response.headers.get("X-Camera-View") || "rgb";
      drawFrame(bitmap);
    } finally {
      bitmap.close();
    }
    frameAt = started;
    cameraError = "";
  } catch (err) {
    stopMotion();
    frameAt = -Infinity;
    cameraError = err.message;
  }
  refresh();
  // The server paces frames. Background tabs can throttle JavaScript timers
  // beyond the lease deadline, so use actual frame arrivals to keep polling.
  if (cameraError) setTimeout(pollCamera, 450);
  else pollCamera();
}

if (token) {
  pollCamera();
  setInterval(refresh, 80);
} else {
  show("mode", "Disconnected", "bad");
  show("message", "Open the full link printed by the Prometheus launcher.");
}
