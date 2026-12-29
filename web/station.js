"use strict";

const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const canvas = el("frame");
const context = canvas.getContext("2d");
const button = el("start-pickup");
const confirmBox = el("confirm");
const now = () => performance.now();
const trialEnded = ["latching", "reviewing", "stopped", "finished"];
const locateBlocked = ["locating", "inspecting", "deciding", "checking", "planning", "moving", ...trialEnded];
const simPickup = data => data?.pickup && data.backend === "sim";
const modes = {
  gpt: ["GPT-6.3 · Simulation", "good", "Choose the last stage. GPT-6.3 selects each action from simulated images. Each run uses model quota. No physical robot is connected."],
  demo: ["Demo · Motion off", "", "Uses a recorded observation. No model call or motor commands."],
  shadow: ["Shadow · Motion off", "good", "Locate mug and Inspect scene each send one head image to GPT-6.3. Motor commands are disabled."],
  pose: ["Poses · Physical robot", "warn", "The Jetson closes both hands and moves the waist and arms. The hands stay closed at rest. Closing this page will not stop motion. Use the physical stop."],
  pose_plan: ["Real poses · Pickup planning only", "warn", "The Jetson moves both arms and hands."],
  execute: ["Real poses · Physical pickup", "warn", "Review the result before moving."],
};

let state = null;
let stateAt = -Infinity;
let frameAt = -Infinity;
let cameraError = "";
let lastEvents = "";
let locating = false;
let active = null;
let usedChallenge = null;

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
    throw new Error(data.error || "Station request failed (" + response.status + ")");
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

const taskList = el("task-list");
const replay = el("replay");
let selectedStage = 0;
let replayRequest = 0;
let simulationPending = false;
let through = 5;
let coffeeFrame = 0;
let coffeeFetching = false;

async function drawCoffeeFrame(sequence) {
  if (!sequence || coffeeFetching || sequence === coffeeFrame) return;
  coffeeFetching = true;
  try {
    const response = await api("coffee.jpg");
    const image = await createImageBitmap(await response.blob());
    try {
      if (state?.simulation?.frame >= sequence) {
        el("coffee-frame").getContext("2d").drawImage(image, 0, 0);
        coffeeFrame = sequence;
      }
    } finally {
      image.close();
    }
  } catch {
    // A new run discards the previous frame. Retry on the next state poll.
  } finally {
    coffeeFetching = false;
  }
}

async function coffeeCommand(action) {
  if (!state?.coffee_console || !currentState() || simulationPending || state.simulation?.running) return;
  el("coffee-frame").getContext("2d").clearRect(0, 0, 640, 480);
  el("coffee-view").hidden = false;
  await simulationCommand("coffee/" + action);
}
el("coffee-initial").addEventListener("click", () => coffeeCommand("initial"));
el("coffee-rest").addEventListener("click", () => coffeeCommand("rest"));
el("coffee-close").addEventListener("click", () => { el("coffee-view").hidden = true; });
async function stopCoffee() {
  if (!state?.coffee_console || !state.simulation?.running) return;
  try {
    await api("coffee/stop", {});
  } catch (err) {
    alertOperator(err.message);
  }
}
el("coffee-stop").addEventListener("click", stopCoffee);

function selectThrough(stage) {
  through = stage;
  for (const [i, item] of [...taskList.children].entries()) {
    item.setAttribute("aria-pressed", String(i + 1 === stage));
    item.classList.toggle("included", i + 1 < stage);
  }
  show("run-gpt", stage === 5 ? "Run all 5 stages" :
       stage === 1 ? "Run stage 1" : "Run stages 1–" + stage);
}

async function simulationCommand(path) {
  if (simulationPending || !currentState()) return;
  simulationPending = true;
  alertOperator("");
  refresh();
  try {
    await api(path, {});
  } catch (err) {
    alertOperator(err.message);
  } finally {
    simulationPending = false;
    refresh();
  }
}
for (const mode of ["demo", "gpt"]) {
  el(mode + "-mode").addEventListener("click", () => simulationCommand("mode/" + mode));
}
el("run-gpt").addEventListener("click", () => {
  if (state?.mode === "gpt" && !el("run-gpt").disabled) simulationCommand("simulate-gpt/" + through);
});

function closePreview() {
  replayRequest++;
  selectedStage = 0;
  if (replay.src) {
    URL.revokeObjectURL(replay.src);
    replay.removeAttribute("src");
    replay.load();
  }
  el("preview").hidden = el("clip-error").hidden = true;
  for (const item of taskList.children) item.setAttribute("aria-pressed", "false");
}

async function previewStage(stage) {
  if (!currentState() || active || state.phase === "moving") return;
  if (state.coffee_console) return coffeeCommand(stage);
  if (state.mode === "gpt") {
    selectThrough(stage);
    return;
  }
  closePreview();
  const request = replayRequest;
  selectedStage = stage;
  taskList.children[stage - 1].setAttribute("aria-pressed", "true");
  el("preview").hidden = false;
  show("preview-title", state.tasks[stage - 1]);
  const local = ["shadow", "demo"].includes(state.mode);
  el("simulate").hidden = !local;
  el("mug-check").hidden = stage !== 1 || state.mode === "pose";
  show("simulate", stage === 1 ? "Simulate stage 1" : "Simulate stages 1–" + stage);
  show("task-help", local ?
    "Run a fresh simulation from the start through this task. The video is a saved example. No camera image is sent and the robot stays under separate control." :
    "Replay only. Open Demo or Shadow to run a new simulation.");
  refresh();
  try {
    const clip = await (await api("replay/" + stage, undefined, 5000)).blob();
    if (request !== replayRequest) return;
    replay.src = URL.createObjectURL(clip);
    await replay.play();
  } catch (err) {
    if (request !== replayRequest || err.name === "NotAllowedError") return;
    el("clip-error").hidden = false;
    show("clip-error", "Could not play the simulation. " + err.message);
  }
}

function updateTasks(data) {
  if (data.pickup) {
    el("tasks").hidden = true;
    show("camera-title", simPickup(data) ? "MuJoCo · Head camera" : "Prometheus · Head camera");
    return;
  }
  if (!data.tasks) return;
  if (!taskList.childElementCount) {
    data.tasks.forEach((title, i) => {
      const task = document.createElement("button");
      const number = document.createElement("span");
      number.textContent = String(i + 1).padStart(2, "0");
      task.append(number, title);
      task.setAttribute("aria-controls", "preview");
      task.setAttribute("aria-pressed", "false");
      task.addEventListener("click", () => previewStage(i + 1));
      taskList.append(task);
    });
    el("tasks").hidden = false;
  }
  const gpt = data.mode === "gpt";
  const sim = data.simulation;
  const coffee = !!data.coffee_console;
  document.body.toggleAttribute("data-coffee", coffee);
  el("coffee-poses").hidden = el("coffee-help").hidden = !coffee;
  show("camera-title", coffee ? "Prometheus · Read-only camera" : "Head camera");
  if (coffee) {
    show("tasks-title", "Arm poses and coffee tasks");
    taskList.setAttribute("aria-label", "Run MuJoCo through the selected coffee task");
    for (const [i, item] of [...taskList.children].entries()) {
      item.setAttribute("aria-controls", "coffee-view");
      item.setAttribute("aria-pressed", String(sim?.action === i + 1));
    }
    el("sim-result").hidden = !sim;
    el("coffee-close").hidden = !!sim?.running;
    if (sim) {
      if (sim.running) el("coffee-view").hidden = false;
      show("sim-result", sim.message, sim.running || sim.cancelled ? "" : sim.passed ? "good" : "bad");
      drawCoffeeFrame(sim.frame);
    }
    return;
  }
  el("sim-modes").hidden = !gpt && data.mode !== "demo";
  if (state?.mode !== data.mode) {
    closePreview();
    for (const item of taskList.children) {
      item.classList.remove("included");
      item.setAttribute("aria-controls", gpt ? "run-gpt" : "preview");
    }
    for (const mode of ["demo", "gpt"]) {
      el(mode + "-mode").setAttribute("aria-pressed", String(data.mode === mode));
    }
    taskList.setAttribute("aria-label", gpt ? "Choose the final simulation stage" : "Choose a coffee task to preview");
    if (gpt) selectThrough(sim?.stage || 5);
  }
  if (gpt && sim?.running && sim.stage !== through) selectThrough(sim.stage);
  el("sim-result").hidden = !sim;
  if (sim) {
    const title = "MuJoCo · " + data.tasks[sim.stage - 1];
    const activity = data.phase === "deciding" ? "Waiting for GPT-6.3" : "Running…";
    show("sim-result", sim.running ? title + " · " + activity :
      title + (sim.cancelled ? " · " : sim.passed ? " · Passed · " : " · Failed · ") + sim.metric,
      sim.running ? "" : sim.passed ? "good" : "bad");
  }
}

el("close-preview").addEventListener("click", () => {
  taskList.children[selectedStage - 1]?.focus();
  closePreview();
});
el("mug-check").addEventListener("click", () => {
  closePreview();
  el("locate").scrollIntoView({block: "center"});
  el("locate").focus({preventScroll: true});
});
el("simulate").addEventListener("click", async () => {
  if (!selectedStage || !currentState() || simulationPending || el("simulate").disabled) return;
  simulationPending = true;
  refresh();
  try {
    await api("simulate/" + selectedStage, {});
  } catch (err) {
    alertOperator(err.message);
  } finally {
    simulationPending = false;
    refresh();
  }
});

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
    const label = reference.final ? "End of motion" : "Image selected for GPT";
    show("reference-label", label + " · " + time + " · Still image");
    image.src = URL.createObjectURL(blob);
    el("reference").hidden = false;
  } catch {
    // A still is optional. It must never replace or qualify the live feed.
    if (key === referenceKey) referenceKey = null;
  }
}

function updateReadings(data) {
  const target = data.target;
  const bridge = data.bridge;
  const gpt = data.mode === "gpt";
  const demo = data.mode === "demo" || gpt;
  show("feedback-title", gpt ? "Simulation progress" : simPickup(data) ? "Simulation feedback" : "Robot feedback");
  show("confidence-label", gpt ? "Source" : "Confidence");
  show("sensor", data.camera.sensor || "");
  const issues = data.planning_issues || [];
  updateReference(data.reference);
  const note = [data.camera.mug_guide && !data.objects?.length ?
    "Yellow outline shows the test area for the rim center. Reach still needs a path check." : "",
    issues.length ? (data.mode === "execute" ? "Pickup blocked. " : "Pixels only. ") +
    issues.join(". ") + "." : "", ...(data.pickup_notes || [])]
    .filter(Boolean).join(" ");
  show("planning-issues", note);
  el("planning-issues").hidden = !note;
  show("pixel", target ? target.uv.map(Math.round).join(", ") + " px" : "—");
  show("confidence", gpt ? "MuJoCo" : target ? Math.round(100 * target.confidence) + "%" : "—");
  show("position", target?.xyz_m ? target.xyz_m.map(n => Math.round(n * 1000)).join(", ") + " mm" : "—");
  const fit = target?.rim_fit;
  el("rim-fit").hidden = !fit;
  if (fit) {
    show("rim-fit", (fit.shadow ? "Preview only · " : "") +
      "Rim visible " + Math.round(100 * fit.support) + "% · Fit " + fit.score.toFixed(3) +
      " (min " + fit.min_score.toFixed(2) + ") · Gap to alternative center " +
      fit.gap.toFixed(3) + " (min " + fit.min_gap.toFixed(2) + ")");
  }
  const depth = data.depth_check;
  el("depth-check").hidden = !depth;
  if (depth) {
    const offset = Number.isFinite(depth.delta_mm) ?
      " · XY difference from RGB " + depth.delta_mm.toFixed(1) + " mm (limit " + depth.limit_mm + " mm)" : "";
    const nearby = Number.isFinite(depth.nearby_z_mm) ?
      " · Nearby surface Z " + Math.round(depth.nearby_z_mm) + " mm · Configured table Z " +
      Math.round(depth.table_z_mm) + " mm" : "";
    const local = Number.isFinite(depth.local_table_mm) ?
      " · Local surface Z near mug " + depth.local_table_mm.toFixed(1) +
      " mm (difference from configured table " + depth.table_delta_mm.toFixed(1) + " mm)" :
      " · Local surface estimate unavailable" + (depth.surface_issue ? " (" + depth.surface_issue + ")" : "");
    const level = Number.isFinite(depth.level_table_mm) ?
      " · Level-table estimate (depth + IMU) " + depth.level_table_mm.toFixed(1) + " mm" : "";
    const coverage = Number.isFinite(depth.surface_sectors) ?
      " · Surface sectors " + depth.surface_sectors + "/16" : "";
    const surface = depth.surface;
    if (surface) {
      const heading = (simPickup(data) ? "MuJoCo · " : data.mode === "execute" ? "Physical · " : "Shadow · ") +
        "Level table Z at mug " + (surface.level_z_m * 1000).toFixed(1) +
        " mm relative to pelvis · Before alignment " + (surface.z_m * 1000).toFixed(1) +
        " mm · IMU correction " + surface.tilt_difference_deg.toFixed(1) +
        "° · Original profile " + depth.configured_mm.toFixed(1) + " mm";
      show("depth-check", heading + " · " + (depth.error || "Depth wall fit" + offset) +
           (surface.tilt_difference_deg > 2 ? " · Verify table level and camera mount." : ""),
           depth.error || depth.delta_mm > depth.limit_mm || surface.tilt_difference_deg > 2 ? "warn" : "");
    } else {
      show("depth-check", (depth.error || "Depth check only · X, Y from mug wall · Z from bench profile · " +
        depth.xyz_m.map(n => Math.round(n * 1000)).join(", ") + " mm" + offset) + nearby + local + level + coverage,
        depth.error || depth.delta_mm > depth.limit_mm ? "warn" : "");
    }
  }
  show("robot", data.robot);
  show("bridge", demo ? "Demo" : bridge.ok ? bridge.mode || "Online" : "Offline",
       demo ? "" : bridge.ok ? "good" : "bad");
  const start = bridge.start_issues;
  const checkingStart = !data.pickup || (data.phase !== "moving" && !trialEnded.includes(data.phase));
  el("start-row").hidden = !checkingStart || (!data.pickup && data.mode !== "shadow");
  show("start-pose", !start ? "Unavailable" : start.length ? "Check pose" :
       bridge.right_at_rest ? "Rest · Shadow OK" : "Shadow OK",
       !start ? "" : start.length ? "warn" : "good");
  if (data.pickup) show("start-pose", ({rest: "Rest", initial: "Initial", other: "Other"})[bridge.right_pose] ||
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
  const panicKnown = !demo && bridge.ok && typeof bridge.panic === "boolean";
  show("panic", !panicKnown ? "—" : bridge.panic ? "Tripped" : !bridge.gpio_ok ? "Check GPIO" : "Clear",
       !panicKnown ? "" : bridge.panic || !bridge.gpio_ok ? "bad" : "good");
  show("reason", bridge.reason || "");
  el("reason").hidden = !bridge.reason || demo;
  show("temperature", Number.isFinite(bridge.temperature) ? bridge.temperature.toFixed(1) + " °C" : "—");
  for (const channel of ["casing", "winding"]) {
    const value = bridge[channel];
    el(channel + "-row").hidden = !value;
    if (value) show(channel, value.peak + " / " + value.limit + " °C",
                    value.peak >= value.limit ? "bad" : value.peak >= value.warning ? "warn" : "");
  }
  el("thermal-block").hidden = !bridge.thermal_block;
  show("thermal-block", bridge.thermal_block || "");
  show("contact", data.contact_kpa ? data.contact_kpa.map(v => v.toFixed(1)).join(" / ") + " kPa" : "—");
  el("close-height").hidden = !Number.isFinite(data.close_target_mm);
  if (Number.isFinite(data.close_target_mm)) {
    const h = data.close_heights;
    const p = data.planned_heights;
    show("close-height", (depth?.surface ? "Above estimated table" : "Above configured table") +
      " · Wrist target at closure " + data.close_target_mm +
      " mm" + (p ? " · Planned index / middle bases " + p.index_base_mm + " / " + p.middle_base_mm +
      " mm" : "") + (h ? " · From joints before closure · Wrist " + h.wrist_mm +
      " mm · Index base " + h.index_base_mm + " mm · Middle base " + h.middle_base_mm + " mm" : ""));
  }
  show("step", data.step || (gpt ? data.phase === "complete" ? "Complete" : "MuJoCo" : data.duration_s ? "Planned duration" : "No motion plan"));
  show("duration", data.duration_s ? data.duration_s.toFixed(1) + " s" : "");
  el("progress").value = data.progress || 0;

  const events = (data.events || []).slice(-6).reverse();
  const signature = JSON.stringify(events);
  if (lastEvents === signature) return;
  lastEvents = signature;
  const objects = data.objects || [];
  el("inventory").hidden = !objects.length;
  el("objects").replaceChildren(...objects.map(obj => {
    const item = document.createElement("li");
    const pixel = document.createElement("span");
    pixel.className = "numeric";
    pixel.textContent = `${obj.u}, ${obj.v} px · ${obj.confidence}%`;
    item.append(document.createTextNode(obj.label), pixel);
    return item;
  }));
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
  const review = data.astra_review;
  el("guide-notice").hidden = !data.guide_enabled || trialEnded.includes(data.phase);
  show("guide-notice", data.guide_status ||
    "Astra checks a new image and joint readings during approach. If approval is missing, the trial stops before the fingers close.");
  el("review-notice").hidden = !(data.pickup && data.review_enabled && data.mode === "execute") ||
    trialEnded.includes(data.phase);
  el("astra-review").hidden = !data.pickup || !review;
  if (!data.pickup || !review) return;
  const [result, tone] = review.outcome === "lift_observed" ? ["Lift observed", "good"] :
    review.outcome === "no_lift" ? ["No lift observed", "bad"] : ["Uncertain", "warn"];
  show("review-result", result, tone);
  show("review-reason", review.reason || "");
}

function updateTask(data) {
  const [mode, tone, source] = modes[data.mode];
  const limits = data.control_limits;
  [measuredTable.min, measuredTable.max] = limits.measured_height_mm;
  const pose = data.mode === "pose";
  const pickup = data.pickup;
  const simulated = simPickup(data);
  const poseSession = data.poses_enabled;
  document.body.dataset.mode = data.mode;
  document.body.toggleAttribute("data-sim-pickup", !!simulated);
  document.body.toggleAttribute("data-pickup", !!pickup);
  updateReview(data);
  const gpt = data.mode === "gpt";
  const stage = data.current_stage;
  show("task-kind", gpt ? "MuJoCo · GPT-6.3" : pose ? "Jetson · Both arms" : "Stage 01 · Right hand");
  show("task-name", gpt ? (stage ? data.tasks[stage - 1] : "Simulate coffee making") :
    pose ? "Robot poses" : "Pick up the mug");
  el("locate").hidden = pose || gpt;
  el("run-gpt").hidden = !gpt;
  el("pose-controls").hidden = simulated || (!poseSession && !pickup && data.mode !== "shadow");
  el("initial-pose").hidden = el("rest-pose").hidden = !!data.coffee_console;
  el("pose-check").hidden = !poseSession || !(pickup ? data.pose_challenge : ["idle", "reported"].includes(data.phase));
  show("pose-note", pickup ? data.pose_block || "The Jetson moves both arms, hands and waist. Closing the page will not stop motion."
    : pose ? data.pose_block || "Rest lowers both arms and keeps the hands closed. Check clearance first."
    : "This session is read-only. Physical pose commands are unavailable.");
  if (simulated) {
    show("mode", data.mode === "execute" ? "MuJoCo · Simulated pickup" : "MuJoCo · Planning only", "good");
  } else {
    show("mode", mode, tone);
  }
  show("source", pickup ? "Locate sends one " + (simulated ? "simulated" : "real") +
    " head image to GPT-6.3 Astra. Planning sends a fresh image for localization and again with rim coordinates, joint, IMU and pressure data. The limit is " + limits.max_observations + (limits.max_observations === 1 ? " observation." : " observations.") : source);
  el("plan-pickup").hidden = el("pickup-status").hidden = !pickup;
  if (pickup) {
    const issues = [...(data.bridge.start_issues || []), ...(data.planning_issues || [])];
    if (!data.bridge.ok) issues.unshift(simulated ? "Waiting for simulation feedback" : "Waiting for robot feedback");
    if (!data.camera.ok) issues.unshift("Waiting for a live head image");
    el("pickup-status").hidden = data.phase === "moving" || trialEnded.includes(data.phase);
    const observation = data.observation_count > 1 ? "Observation " + data.observation_count + " of " + limits.max_observations + " · " : "";
    show("pickup-status", observation + (issues.length ? "Planning unavailable. " + issues.join(" · ") :
      data.skills ? "Astra · " + data.skills.join(" → ") :
      "Planning sends no motor commands."),
      issues.length ? "warn" : "");
  }
  show("phase", data.phase[0].toUpperCase() + data.phase.slice(1),
       ({ complete: "good", ready: "good", preview: "good", finished: "good", error: "bad",
          stopped: "bad", moving: "warn", rejected: "bad", unconfirmed: "bad",
          reported: "warn" })[data.phase] || "");
  if (["shadow", "execute", "pose_plan"].includes(data.mode) && Number.isFinite(data.decision_s)) {
    show("phase", (data.phase === "reviewing" ? "Astra review · " : "Awaiting GPT · ") +
      data.decision_s.toFixed(1) + " s", "warn");
  }
  show("message", data.message);
  show("locate-label", data.phase === "locating" ? "Locating…" :
       data.phase === "planning" ? "Planning…" : data.target ? "Locate mug again" : "Locate mug");
  el("scene").hidden = pickup || data.mode !== "shadow";
  show("scene", data.phase === "inspecting" ? "Inspecting…" : "Inspect scene");
  el("controls").hidden = !pickup && data.mode !== "execute";
  el("table-check").hidden = !(data.level_table && data.mode === "execute");
  show("table-label", (simulated ? "Simulated" : "Measured") + " tabletop minus pelvis height (mm)");
  el("real-confirmation").hidden = simulated;
  el("sim-confirmation").hidden = !simulated;
  el("confirm").parentElement.hidden = data.mode !== "execute";
  el("pickup-help").hidden = data.mode !== "execute" && !pickup;
  if (pickup && trialEnded.includes(data.phase)) {
    el("pickup-help").hidden = true;
  } else if (pickup && data.pickup_blocks?.length) {
    show("pickup-help", data.pickup_blocks.join(" · "), "warn");
  } else if (pickup && data.mode === "execute" && data.phase === "preview" && data.skills?.length) {
    show("pickup-help", "No executable path. " + data.message, "warn");
  } else if (pickup && data.mode === "execute" && ["idle", "preview", "reported"].includes(data.phase)) {
    show("pickup-help", "Select Plan pickup with GPT-6.3. The confirmation becomes available when the plan is Ready.");
  } else if (simulated) {
    show("pickup-help", "Keep this window in focus during the simulated pickup. Stop simulation or Escape ends the trial.");
  } else {
    show("pickup-help", "One click starts the pickup. Stay here and supervise. Stop robot or Escape requests a stop. Use the physical stop for emergencies.");
  }
  const simulation = gpt || data.coffee_console;
  el("stop").hidden = !poseSession && data.mode !== "execute" && !(simulation && data.simulation?.running);
  show("stop-label", simulation || simulated ? "Stop simulation" : "Stop robot");
}

// Draw in sensor pixels. CSS scales the image and marker together.
function drawFrame(bitmap) {
  context.drawImage(bitmap, 0, 0);
  const guide = state?.camera?.mug_guide;
  if (["shadow", "pose_plan", "execute"].includes(state?.mode) && guide?.length && !state.objects?.length) {
    context.save();
    context.beginPath();
    context.rect(0, 60, 640, 360);
    context.clip();
    context.beginPath();
    guide.forEach(([x, y], i) => i ? context.lineTo(x, y) : context.moveTo(x, y));
    context.closePath();
    context.lineWidth = 4;
    context.strokeStyle = "#122631";
    context.stroke();
    context.setLineDash([8, 4]);
    context.lineWidth = 2;
    context.strokeStyle = "#ffdf65";
    context.stroke();
    context.restore();
  }
  if (state?.mode === "shadow" && state.phase === "preview" && state.objects?.length) {
    context.save();
    context.font = "bold 12px system-ui";
    context.textAlign = "center";
    context.textBaseline = "middle";
    state.objects.forEach(({u, v}, index) => {
      context.fillStyle = "#06362e";
      context.strokeStyle = "#58ffce";
      context.lineWidth = 2;
      context.beginPath();
      context.arc(u, v, 10, 0, 2 * Math.PI);
      context.fill();
      context.stroke();
      context.fillStyle = "white";
      context.fillText(String(index + 1), u, v);
    });
    context.restore();
  }
  if (!state?.target || ["moving", "locating", ...trialEnded].includes(state.phase)) return;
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
const live = () => currentState() && state.camera.ok && now() - frameAt < state.control_limits.frame_age_ms && !document.hidden;
const healthy = () => live() && state.mode === "execute" && state.bridge.ok &&
  state.bridge.ready && state.bridge.panic === false && document.hasFocus();
const measuredTable = el("table-measured");
const heightMatches = () => !state?.level_table ||
  Math.abs(measuredTable.valueAsNumber - state?.target?.table_offset_mm) <= state.control_limits.height_agreement_mm;
const ready = () => !locating && healthy() && heightMatches() && state.phase === "ready" &&
  state.challenge && state.challenge !== usedChallenge && !state.pickup_blocks?.length;
const poseToken = data => data?.pickup ? data.pose_challenge : data?.challenge;
const poseReady = () => live() && state.poses_enabled && !active && !locating &&
  ["idle", "reported", "preview"].includes(state.phase) &&
  state.bridge.ok && state.bridge.ready && state.bridge.panic === false &&
  poseToken(state) && poseToken(state) !== usedChallenge && document.hasFocus();

function refresh() {
  const fresh = currentState();
  const connected = live();
  if (active && fresh && trialEnded.includes(state.phase)) clearSession();
  if (active && (!healthy() || !["ready", "moving"].includes(state.phase) ||
                 state.challenge !== active.challenge)) stopMotion();
  if (!fresh && state) {
    const simulated = simPickup(state);
    state = null;
    show("phase", "Disconnected", "bad");
    show("message", simulated ? "Simulation data unavailable. Check the local console." :
      "Station data unavailable. Check the robot and the physical stop.");
    for (const id of ["pixel", "confidence", "position", "bridge", "panic", "temperature", "contact", "step"]) {
      show(id, "—");
    }
    el("reason").hidden = true;
    el("start-row").hidden = el("start-details").hidden = el("tilt-row").hidden = true;
    el("rim-fit").hidden = el("depth-check").hidden = el("pickup-status").hidden = true;
    el("astra-review").hidden = el("shoulder-row").hidden = el("finger-row").hidden = true;
    el("casing-row").hidden = el("winding-row").hidden = el("thermal-block").hidden = true;
    el("sim-result").hidden = true;
    el("planning-issues").hidden = el("inventory").hidden = true;
    lastEvents = "";
    show("sensor", "");
    el("progress").value = 0;
    show("duration", "");
  }
  if (!connected && !canvas.hidden) context.clearRect(0, 0, canvas.width, canvas.height);
  canvas.hidden = !connected;
  el("offline").hidden = connected;
  if (!connected) {
    show("camera-message", !fresh ? "Waiting for station data" :
         state.camera.error || cameraError || "Waiting for a fresh image");
  }
  if (connected && state.mode === "gpt") {
    const waiting = state.phase === "deciding";
    show("feed", waiting ? "Awaiting GPT" : state.target ? "Simulated" : "Preview",
         waiting ? "warn" : "good");
    const elapsed = waiting ? state.decision_s : state.sim_time_s;
    show("age", Number.isFinite(elapsed) ? elapsed.toFixed(1) + " s" : "");
  } else {
    show("feed", connected ? (state.mode === "demo" ? "Replay" : simPickup(state) ? "Simulated" : "Live") : "Offline",
         connected ? "good" : "bad");
    show("age", connected && Number.isFinite(state.camera.age_ms) ?
         state.camera.age_ms + " ms" : "");
  }
  const locked = !fresh || !!active || ["moving", "latching", "checking", "reviewing"].includes(state.phase);
  if (locked && selectedStage) closePreview();
  const simBusy = simulationPending || !!state?.simulation?.running;
  const coffeeLocked = locked || simBusy || locating || locateBlocked.includes(state?.phase);
  for (const item of taskList.children) {
    item.disabled = state?.coffee_console ? coffeeLocked : locked || (state?.mode === "gpt" && simBusy);
  }
  el("coffee-initial").disabled = el("coffee-rest").disabled = !state?.coffee_console || coffeeLocked;
  el("coffee-stop").disabled = !state?.coffee_console || !state?.simulation?.running;
  for (const mode of ["demo", "gpt"]) {
    el(mode + "-mode").disabled = locked || simBusy || locating || state?.phase === "locating" || state?.mode === mode;
  }
  el("run-gpt").disabled = locked || simBusy || state?.mode !== "gpt";
  el("simulate").disabled = locked || simBusy || locating || locateBlocked.includes(state.phase);
  const pickupBlocked = state?.mode === "execute" && state.planning_issues?.length > 0;
  el("locate").disabled = !connected || locating || !!active || simBusy || pickupBlocked ||
    (state?.pickup && ["error", "unconfirmed", "rejected"].includes(state.phase)) ||
    locateBlocked.includes(state.phase);
  el("scene").disabled = el("locate").disabled;
  el("plan-pickup").disabled = !state?.pickup || el("locate").disabled ||
    state.bridge.right_pose !== "initial" || state.bridge.start_issues?.length !== 0 ||
    state.planning_issues?.length > 0;
  const check = el("pose-confirm");
  check.disabled = !poseReady();
  if (check.disabled) check.checked = false;
  el("rest-pose").disabled = check.disabled || !check.checked || (state?.pickup && state.bridge.right_pose !== "initial");
  el("initial-pose").disabled = check.disabled || !check.checked || (state?.pickup && state.bridge.right_pose !== "rest");
  measuredTable.disabled = !connected || !!active || trialEnded.includes(state?.phase);
  if (state?.level_table && state.mode === "execute") {
    const z = state.target?.table_offset_mm;
    const tolerance = state.control_limits.height_agreement_mm;
    const delta = Math.abs(measuredTable.valueAsNumber - z);
    const guidance = simPickup(state) ? "Enter the simulated bench height relative to the pelvis (+58 mm in the default scene). " :
      "Measure both heights from the floor in the initial pose. Enter their vertical difference independently of the local Z estimate. ";
    show("table-match", guidance +
         (Number.isFinite(z) ? "Estimated vertical difference " + z.toFixed(1) +
           " mm. " + (Number.isFinite(delta) ? "Discrepancy " + delta.toFixed(1) + " mm (limit " + tolerance + " mm)." :
           "Agreement within " + tolerance + " mm required.") :
           "Positive when the table is higher."), heightMatches() ? "" : "warn");
  }
  confirmBox.disabled = !ready() || !!active;
  if (confirmBox.disabled && !active) confirmBox.checked = false;
  button.disabled = !!active || !(ready() && confirmBox.checked);
  const simulated = document.body.hasAttribute("data-sim-pickup");
  show("start-pickup", active ? "Pickup running…" :
       state?.pickup && state.mode !== "execute" ? (simulated ? "Simulated pickup disabled" : "Physical pickup disabled") :
       simulated ? "Start simulated pickup" : "Start pickup");
}

function clearSession() {
  if (active) clearInterval(active.timer);
  active = null;
  confirmBox.checked = false;
  button.disabled = true;
}

function stopMotion(force = false) {
  if (!active && !force) return;
  if (document.body.hasAttribute("data-coffee")) return stopCoffee();
  if (document.body.dataset.mode === "gpt") {
    api("cancel-simulation", {}).catch(err => alertOperator(err.message));
    return;
  }
  clearSession();
  const warning = document.body.hasAttribute("data-sim-pickup") ?
    "Simulation stop not confirmed. " : "Stop not confirmed. Use the physical stop. ";
  api("stop", {}).catch(err => alertOperator(warning + err.message));
}

// A single confirmed click starts a supervised trial. A heartbeat can only
// renew that trial while the page is focused and telemetry remains healthy.
button.addEventListener("click", async () => {
  if (button.disabled || active || !ready() || !confirmBox.checked) return;
  usedChallenge = state.challenge;
  const session = {challenge: usedChallenge};
  active = session;
  alertOperator("");
  refresh();
  const fail = err => {
    if (active !== session) return;
    stopMotion();
    alertOperator(err.message);
  };
  try {
    const payload = {challenge: session.challenge};
    if (state.level_table) payload.measured_mm = measuredTable.valueAsNumber;
    await api("start", payload, state.control_limits.request_timeout_ms);
    if (active !== session) return;
    const beat = () => {
      if (!healthy()) return stopMotion();
      api("heartbeat", {challenge: session.challenge}, state.control_limits.request_timeout_ms).catch(fail);
    };
    session.timer = setInterval(beat, 100);
    beat();
  } catch (err) {
    fail(err);
  }
});

for (const event of ["blur", "pagehide", "resize"]) {
  window.addEventListener(event, () => stopMotion());
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopMotion();
    frameAt = stateAt = -Infinity;
    refresh();
  }
});
el("stop").addEventListener("pointerdown", () => stopMotion(true));
el("stop").addEventListener("click", event => { if (!event.detail) stopMotion(true); });
window.addEventListener("keydown", event => {
  if (event.key === "Escape" && !el("stop").hidden && !event.repeat) stopMotion(true);
});
confirmBox.addEventListener("change", refresh);
measuredTable.addEventListener("input", () => { confirmBox.checked = false; refresh(); });
el("pose-confirm").addEventListener("change", refresh);
async function requestPose(path) {
  if (!poseReady() || !el("pose-confirm").checked) return;
  usedChallenge = poseToken(state);
  refresh();
  alertOperator("");
  try {
    await api(path, { challenge: usedChallenge });
  } catch (err) {
    alertOperator("Check the robot and panel before any further action. " + err.message);
  }
}
for (const path of ["initial-pose", "rest-pose"]) {
  el(path).addEventListener("click", () => requestPose(path));
}
async function observe(action) {
  if (active || locating || !live() || locateBlocked.includes(state.phase)) return;
  locating = true;
  confirmBox.checked = false;
  alertOperator("");
  refresh();
  try {
    await api(action, {});
  } catch (err) {
    alertOperator(err.message);
  } finally {
    locating = false;
    refresh();
  }
}
el("locate").addEventListener("click", () => observe("locate"));
el("plan-pickup").addEventListener("click", () => observe("plan-pickup"));
el("scene").addEventListener("click", () => observe("scene"));

async function pollState() {
  const started = now();
  try {
    const response = await api("state");
    const data = await response.json();
    if (data.bridge?.right_pose !== "initial") measuredTable.value = "";
    if (state?.challenge !== data.challenge || poseToken(state) !== poseToken(data)) {
      confirmBox.checked = false;
      el("pose-confirm").checked = false;
    }
    updateTask(data);
    updateTasks(data);
    updateReadings(data);
    state = data;
    stateAt = started;
  } catch (err) {
    stopMotion();
    stateAt = -Infinity;
    refresh();
    show("phase", "Disconnected", "bad");
    show("message", err.message);
  }
  refresh();
  const interval = state?.coffee_console && state.simulation?.running ? 40 :
    state?.simulation?.running || ["locating", "inspecting", "moving"].includes(state?.phase)
    ? 100 : 250;
  setTimeout(pollState, Math.max(30, interval - (now() - started)));
}

async function pollCamera() {
  const started = now();
  try {
    const response = await api("frame.jpg");
    const bitmap = await createImageBitmap(await response.blob());
    try {
      if (bitmap.width !== canvas.width || bitmap.height !== canvas.height) {
        throw new Error("Unexpected image size");
      }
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
  const streaming = ["shadow", "execute", "pose", "pose_plan"].includes(state?.mode);
  const interval = streaming || (state?.mode === "gpt" && state.phase === "simulating") ? 40 : 100;
  setTimeout(pollCamera, Math.max(20, (cameraError ? 450 : interval) - (now() - started)));
}

if (token) {
  pollState();
  pollCamera();
  setInterval(refresh, 80);
} else {
  show("mode", "Disconnected", "bad");
  show("message", "Open the full link printed by the Prometheus launcher.");
}
