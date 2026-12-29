"use strict";

const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const now = () => performance.now();
const tones = {
  running: "good", passed: "good", finished: "good",
  blocked: "warn", stopped: "bad", failed: "bad", error: "bad",
};
const attestations = new Map([
  ["/api/check-entry", "Confirm observed start"],
  ["/api/confirm-external", "Record external completion"],
]);
let state = null;
let stateAt = -Infinity;
let sending = false;
let stopping = false;
let submitted = null;
let currentList = "";
let currentMetrics = "";

async function api(path, body) {
  const options = {
    headers: {"X-Station": token},
    cache: "no-store", redirect: "error", signal: AbortSignal.timeout(1800),
  };
  if (body) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
    options.keepalive = path === "/api/stop";
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "Station request failed (" + response.status + ")");
  }
  return response;
}

function text(node, value) {
  if (node.textContent !== String(value)) node.textContent = String(value);
}

function notice(id, message) {
  text(el(id), message);
  el(id).hidden = !message;
}

function status(node, value) {
  text(node, value.charAt(0).toUpperCase() + value.slice(1));
  node.dataset.tone = tones[value] || "";
}

function showSequence(tasks, current) {
  const enabled = tasks.filter(t => t.status !== "skipped");
  const passed = enabled.filter(t => ["passed", "observed"].includes(t.status)).length;
  text(el("count"), passed + " of " + enabled.length + (state.backend === "real" ? " recorded" : " passed"));
  el("progress").max = Math.max(1, enabled.length);
  el("progress").value = passed;

  // Keep open condition details and keyboard focus stable across sensor updates.
  const list = el("sequence");
  const ids = JSON.stringify(tasks.map(t => t.id));
  if (ids !== currentList) {
    list.replaceChildren(...tasks.map(() => el("task").content.cloneNode(true)));
    currentList = ids;
  }
  tasks.forEach((task, i) => {
    const item = list.children[i];
    item.dataset.status = task.status;
    if (task.id === current) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
    text(item.querySelector(".num"), String(task.number).padStart(2, "0"));
    text(item.querySelector(".name"), task.title);
    status(item.querySelector(".status"), task.status);
    text(item.querySelector(".condition"), task.requirement || "No extra starting condition.");
  });
}

function showMetrics(metrics) {
  const signature = JSON.stringify(metrics);
  if (signature === currentMetrics) return;
  currentMetrics = signature;
  const entries = Object.entries(metrics);
  el("metrics").hidden = !entries.length;
  el("metrics").replaceChildren(...entries.map(([label, value]) => {
    const group = document.createElement("div");
    const key = document.createElement("dt");
    const reading = document.createElement("dd");
    text(key, state.backend === "sim" && label === "Time (s)" ? "Simulation time (s)" : label);
    text(reading, value ?? "—");
    group.append(key, reading);
    return group;
  }));
}

// Display the wire units and finger order from primitives.py, before any I/O conversion.
function describeCommand({op, side, frame, args = []}) {
  const origin = frame.replaceAll("_", " ");
  const values = args.map(n => Number(n.toFixed(5)));
  const vector = (start, size = 3) => values.slice(start, start + size).join(", ");
  const angles = start => "Roll, pitch, yaw " + vector(start) + "°";
  const fingers = start => "Thumb " + vector(start) + " · Middle " + vector(start + 3, 2) +
    " · Index " + vector(start + 5, 2) + " (rad)";
  switch (op) {
    case "pose":
      return ["Pose " + side + " wrist relative to " + origin,
        "XYZ " + vector(0) + " mm · " + angles(3), args.length === 13 && fingers(6)];
    case "shift":
      return ["Shift " + side + " wrist along table axes", "ΔXYZ " + vector(0) + " mm"];
    case "hand":
      return ["Set " + side + " hand angles", fingers(0)];
    case "pivot":
      return ["Pivot " + side + " wrist relative to " + origin,
        "Axis " + "XYZ"[args[15]] + " · " + values[16] + "° → " + values[17] + "°",
        "Path XYZ (mm) · Start " + vector(0) + " · Control " + vector(3) + " · End " + vector(6),
        "Wrist to pivot " + vector(9) + " mm · " + angles(12)];
    case "hold":
      return ["Hold both hands in place"];
    case "wait_until": {
      const signals = {boiled: "water boils", drained: "coffee drains"};
      return ["Hold both hands until " + (signals[frame] || origin)];
    }
    default:
      return [op + " · " + side + " · " + origin, values.join(", ")];
  }
}

function commandItem(command) {
  const item = document.createElement("li");
  const row = document.createElement("div");
  const title = document.createElement("strong");
  const time = document.createElement("span");
  const [label, ...parameters] = describeCommand(command);
  row.className = "row";
  time.className = "numeric";
  text(title, label);
  text(time, (command.op === "wait_until" ? "Max " : "") + command.seconds + " s");
  row.append(title, time);
  item.append(row);
  for (const line of parameters.filter(Boolean)) {
    const detail = document.createElement("p");
    text(detail, line);
    item.append(detail);
  }
  return item;
}

const decisionKeys = new WeakMap();

function thinkingLabel(seconds) {
  const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
  const remainder = String(Math.floor(seconds % 60)).padStart(2, "0");
  return "Thinking · " + minutes + ":" + remainder;
}

function showDecisions(decisions, tasks, thinking) {
  el("decisions").hidden = !decisions?.length;
  if (!decisions?.length) return;
  const latest = el("latest-decision");
  const history = el("decision-history");
  const count = decisions.length - 1;
  el("earlier").hidden = count === 0;
  text(el("earlier-count"), "Earlier decisions (" + count + ")");

  // New rounds arrive at the front of history. Keep expanded rows and scroll positions
  // intact while newer evidence is arriving or the station repeats an unchanged reading.
  const template = el("decision").content.firstElementChild;
  if (!latest.firstElementChild) {
    latest.append(template.cloneNode(true));
    latest.firstElementChild.open = true;
  }
  while (history.childElementCount < count) history.prepend(template.cloneNode(true));
  while (history.childElementCount > count) history.lastElementChild.remove();
  decisions.forEach((decision, i) => {
    const row = i === count ? latest.firstElementChild : history.children[count - i - 1];
    const signature = JSON.stringify(decision);
    if (decisionKeys.get(row) === signature) return;
    const {task, round, action, evidence, commands = []} = decision;
    const number = tasks.find(t => t.id === task)?.number;
    const step = number ? "Task " + String(number).padStart(2, "0") : task;
    text(row.querySelector(".turn"), step + " · " + (round === null ? "Localization" : "Round " + round));
    const badge = row.querySelector(".badge");
    const requests = commands.length + (commands.length === 1 ? " command" : " commands");
    const labels = {act: requests + " requested", finish: "Finish requested", stop: "Stop requested", rejected: "Rejected before motion"};
    status(badge, labels[action] || action);
    badge.dataset.tone = {thinking: "thinking", act: "good", stop: "bad", rejected: "bad"}[action] || "";
    text(row.querySelector(".evidence"), evidence || "Awaiting evidence.");
    const list = row.querySelector(".commands");
    list.replaceChildren(...commands.map(commandItem));
    list.scrollTop = 0;
    decisionKeys.set(row, signature);
  });
  // The server clock advances even when the decision itself is unchanged.
  if (thinking) text(latest.querySelector(".badge"), thinking);
}

const fresh = () => state && now() - stateAt < 2000;
const simActive = () => state?.backend === "sim" && ["running", "planning"].includes(state.phase);
const canStart = () => fresh() && state.backend === "sim" && state.execute && state.can_start && state.challenge;
const canReport = () => fresh() && state.backend === "real" && state.challenge &&
  state.attestation && attestations.has(state.confirm_path);

function controls() {
  const waiting = sending || submitted === state?.challenge;
  el("controls").hidden = !canStart();
  el("observation").hidden = !canReport();
  el("confirm").disabled = waiting || !canStart();
  el("witness").disabled = waiting || !canReport();
  el("start").disabled = el("confirm").disabled || !el("confirm").checked;
  el("report").disabled = el("witness").disabled || !el("witness").checked;
  el("stop").hidden = el("hint").hidden = !simActive();
  el("stop").disabled = stopping;
}

function resetConfirmation() {
  el("witness").checked = el("confirm").checked = false;
}

function render(data) {
  if (!["sim", "real"].includes(data.backend) || !Array.isArray(data.tasks)) {
    throw new Error("This station does not provide a workflow.");
  }
  if (data.challenge !== state?.challenge || data.current !== state?.current ||
      data.attestation !== state?.attestation || data.confirm_path !== state?.confirm_path ||
      data.backend !== state?.backend || data.can_start !== state?.can_start) {
    resetConfirmation();
    notice("error", "");
  }
  state = data;
  stateAt = now();
  const real = data.backend === "real";
  el("read-only").hidden = !real;
  text(el("mode"), real ? "Physical G1 · Read only" : (data.device || "MuJoCo") + (data.execute ? " · Simulation" : " · Preview"));
  el("mode").dataset.tone = real ? "warn" : "good";
  status(el("phase"), data.phase);
  const task = data.tasks.find(t => t.id === data.current);
  text(el("step"), task ? "Task " + String(task.number).padStart(2, "0") : "Coffee workflow");
  text(el("title"), task?.title || (data.phase === "finished" ? "Sequence complete" : "Task overview"));
  notice("message", data.message || "");
  el("entry").hidden = !task?.requirement || data.phase === "finished";
  text(el("requirement"), task?.requirement || "");
  const thinking = data.thinking_s == null ? "" : thinkingLabel(data.thinking_s);
  const action = data.action || (real ? "Observation only" : "No active movement");
  text(el("action"), thinking ? "Simulation paused while Astra analyzes the scene." : action);
  notice("policy", thinking ? "Astra · " + thinking : data.policy || "");
  el("policy").dataset.tone = thinking ? "thinking" : "";
  el("recording").hidden = !data.recording;
  text(el("attestation"), data.attestation || "");
  text(el("report"), attestations.get(data.confirm_path) || "");
  showSequence(data.tasks, data.current);
  showMetrics(data.metrics || {});
  showDecisions(data.decisions, data.tasks, thinking);
  controls();
}

async function confirmAction(simulation) {
  if (sending || submitted === state?.challenge) return;
  if (simulation ? !canStart() || !el("confirm").checked : !canReport() || !el("witness").checked) return;
  const path = simulation ? "/api/start" : state.confirm_path;
  const challenge = state.challenge;
  sending = true;
  resetConfirmation();
  controls();
  notice("error", "");
  try {
    await api(path, {challenge});
    submitted = challenge;
  } catch (error) {
    notice("error", error.message + ". Check the current task before continuing.");
  } finally {
    sending = false;
    controls();
  }
}

async function stop() {
  if (!simActive() || stopping) return;
  stopping = true;
  controls();
  try {
    await api("/api/stop", {});
  } catch (error) {
    notice("error", "Simulation stop unconfirmed. " + error.message);
  } finally {
    stopping = false;
    controls();
  }
}

el("confirm").addEventListener("change", controls);
el("witness").addEventListener("change", controls);
el("start").addEventListener("click", () => confirmAction(true));
el("report").addEventListener("click", () => confirmAction(false));
el("stop").addEventListener("click", stop);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !event.repeat) stop();
});

async function poll() {
  try {
    const response = await api("/api/state");
    render(await response.json());
    notice("connection", "");
  } catch (error) {
    stateAt = -Infinity;
    resetConfirmation();
    controls();
    notice("connection", "Station data unavailable. Displayed readings may be stale. " + error.message);
  }
  setTimeout(poll, document.hidden ? 1500 : 250);
}

async function camera() {
  const canvas = el("frame");
  if (!document.hidden) {
    try {
      const response = await api("/api/frame.jpg");
      const frame = await createImageBitmap(await response.blob());
      try {
        if (canvas.width !== frame.width || canvas.height !== frame.height) {
          canvas.width = frame.width;
          canvas.height = frame.height;
        }
        canvas.getContext("2d").drawImage(frame, 0, 0);
      } finally {
        frame.close();
      }
      canvas.hidden = false;
      el("offline").hidden = true;
      const ended = state?.backend === "sim" && ["finished", "stopped", "error"].includes(state.phase);
      text(el("feed"), ended ? "Last frame" : "Connected");
      el("feed").dataset.tone = ended ? "" : "good";
    } catch (error) {
      canvas.hidden = true;
      el("offline").hidden = false;
      text(el("camera-message"), error.message);
      text(el("feed"), "Unavailable");
      el("feed").dataset.tone = "bad";
    }
  }
  setTimeout(camera, document.hidden || canvas.hidden ? 500 : 65);
}

if (token) {
  poll();
  camera();
} else {
  notice("connection", "Open the full operator console URL printed in the terminal, including the private session fragment.");
}
