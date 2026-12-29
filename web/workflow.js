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
    text(key, label);
    text(reading, value ?? "—");
    group.append(key, reading);
    return group;
  }));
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
  text(el("mode"), real ? "Physical G1 · Read only" : data.execute ? "MuJoCo · Simulation" : "MuJoCo · Preview");
  el("mode").dataset.tone = real ? "warn" : "good";
  status(el("phase"), data.phase);
  const task = data.tasks.find(t => t.id === data.current);
  text(el("step"), task ? "Task " + String(task.number).padStart(2, "0") : "Coffee workflow");
  text(el("title"), task?.title || (data.phase === "finished" ? "Sequence complete" : "Task overview"));
  notice("message", data.message || "");
  el("entry").hidden = !task?.requirement || data.phase === "finished";
  text(el("requirement"), task?.requirement || "");
  text(el("action"), data.action || (real ? "Observation only" : "No active movement"));
  notice("policy", data.policy || "");
  el("recording").hidden = !data.recording;
  text(el("attestation"), data.attestation || "");
  text(el("report"), attestations.get(data.confirm_path) || "");
  showSequence(data.tasks, data.current);
  showMetrics(data.metrics || {});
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
