"use strict";

const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const canvas = el("frame");
const context = canvas.getContext("2d");
const button = el("hold");
const confirmBox = el("confirm");
const now = () => performance.now();
const locateBlocked = ["locating", "planning", "moving", "stopped", "finished"];
const modes = {
  demo: ["Demo · Motion off", "", "Uses a recorded observation. No model call or motor commands."],
  shadow: ["Shadow · Motion off", "good", "Sends one head image to GPT-6.3. Motor commands are disabled."],
  execute: ["Physical robot", "warn", "Sends one head image to GPT-6.3. Review the result before moving."],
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

function updateReadings(data) {
  const target = data.target;
  const bridge = data.bridge;
  const demo = data.mode === "demo";
  show("pixel", target ? target.uv.map(Math.round).join(", ") + " px" : "—");
  show("confidence", target ? Math.round(100 * target.confidence) + "%" : "—");
  show("position", target?.xy_m ? target.xy_m.map(n => Math.round(n * 1000)).join(", ") + " mm" : "—");
  show("robot", data.robot);
  show("bridge", demo ? "Demo" : bridge.ok ? bridge.mode || "Online" : "Offline",
       demo ? "" : bridge.ok ? "good" : "bad");
  const panicKnown = !demo && bridge.ok && typeof bridge.panic === "boolean";
  show("panic", !panicKnown ? "—" : bridge.panic ? "Tripped" : !bridge.gpio_ok ? "Check GPIO" : "Clear",
       !panicKnown ? "" : bridge.panic || !bridge.gpio_ok ? "bad" : "good");
  show("reason", bridge.reason || "");
  el("reason").hidden = !bridge.reason || demo;
  show("temperature", Number.isFinite(bridge.temperature) ? bridge.temperature.toFixed(1) + " °C" : "—");
  show("contact", data.contact_kpa ? data.contact_kpa.map(v => v.toFixed(1)).join(" / ") + " kPa" : "—");
  show("step", data.step || (data.duration_s ? "Planned duration" : "No motion plan"));
  show("duration", data.duration_s ? data.duration_s.toFixed(1) + " s" : "");
  el("progress").value = data.progress || 0;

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

function updateTask(data) {
  const [mode, tone, source] = modes[data.mode];
  document.body.dataset.mode = data.mode;
  show("mode", mode, tone);
  show("source", source);
  show("phase", data.phase[0].toUpperCase() + data.phase.slice(1),
       ({ ready: "good", preview: "good", finished: "good", error: "bad",
          stopped: "bad", moving: "warn" })[data.phase] || "");
  show("message", data.message);
  show("locate-label", data.phase === "locating" ? "Locating…" :
       data.phase === "planning" ? "Planning…" : data.target ? "Locate mug again" : "Locate mug");
  el("controls").hidden = el("stop").hidden = data.mode !== "execute";
}

// Draw in sensor pixels. CSS scales the image and marker together.
function drawFrame(bitmap) {
  context.drawImage(bitmap, 0, 0);
  if (!state?.target || ["moving", "locating", "stopped", "finished"].includes(state.phase)) return;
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

const currentState = () => now() - stateAt < 480;
const live = () => currentState() && state.camera.ok && now() - frameAt < 400 && !document.hidden;
const healthy = () => live() && state.mode === "execute" && state.bridge.ok &&
  state.bridge.ready && state.bridge.panic === false && document.hasFocus();
const ready = () => !locating && healthy() && state.phase === "ready" &&
  state.challenge && state.challenge !== usedChallenge;

function refresh() {
  const fresh = currentState();
  const connected = live();
  if (active && (!healthy() || !["ready", "moving"].includes(state.phase) ||
                 state.challenge !== active.challenge)) stopMotion();
  if (!fresh && state) {
    state = null;
    show("phase", "Disconnected", "bad");
    show("message", "Station data unavailable. Check the robot and the physical stop.");
    for (const id of ["pixel", "confidence", "position", "bridge", "panic", "temperature", "contact", "step"]) {
      show(id, "—");
    }
    el("reason").hidden = true;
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
  show("feed", connected ? (state.mode === "demo" ? "Replay" : "Live") : "Offline",
       connected ? "good" : "bad");
  show("age", connected && Number.isFinite(state.camera.age_ms) ?
       state.camera.age_ms + " ms" : "");
  el("locate").disabled = !connected || locating || !!active || locateBlocked.includes(state.phase);
  confirmBox.disabled = !ready() || !!active;
  if (confirmBox.disabled && !active) confirmBox.checked = false;
  button.disabled = !active && !(ready() && confirmBox.checked);
  button.classList.toggle("active", !!active);
  show("hold", active ? "Release to stop" : "Hold to run pickup");
}

// The controller issues a single-use challenge. Releasing the pointer consumes
// it even if the start response is still in flight. No polling path can start.
function stopMotion(force = false) {
  if (!active && !force) return;
  if (active) {
    clearInterval(active.timer);
    active = null;
  }
  confirmBox.checked = false;
  button.disabled = true;
  api("stop", {}).catch(err => alertOperator("Stop not confirmed. Use the physical stop. " + err.message));
}

function inside(event) {
  const rect = button.getBoundingClientRect();
  return event.clientX >= rect.left && event.clientX < rect.right &&
         event.clientY >= rect.top && event.clientY < rect.bottom;
}

button.addEventListener("pointerdown", event => {
  if (button.disabled || !event.isPrimary || event.button !== 0 || active || !ready() || !confirmBox.checked) return;
  event.preventDefault();
  button.setPointerCapture(event.pointerId);
  usedChallenge = state.challenge;
  const session = { id: event.pointerId, challenge: usedChallenge, pointer: event };
  active = session;
  alertOperator("");
  const fail = err => {
    if (active !== session) return;
    stopMotion();
    alertOperator(err.message);
  };
  api("start", { challenge: session.challenge }, 400).catch(fail);
  session.timer = setInterval(() => {
    if (!healthy() || !inside(session.pointer) || !button.hasPointerCapture(session.id)) {
      stopMotion();
      return;
    }
    api("hold", { challenge: session.challenge }, 350).catch(fail);
  }, 100);
  refresh();
});

button.addEventListener("pointermove", event => {
  if (!active || active.id !== event.pointerId) return;
  active.pointer = event;
  if (!(event.buttons & 1) || !inside(event)) stopMotion();
});
for (const event of ["pointerup", "pointercancel", "pointerleave", "lostpointercapture"]) {
  button.addEventListener(event, () => stopMotion());
}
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
el("locate").addEventListener("click", async () => {
  if (active || locating || !live() || locateBlocked.includes(state.phase)) return;
  locating = true;
  confirmBox.checked = false;
  alertOperator("");
  refresh();
  try {
    await api("locate", {});
  } catch (err) {
    alertOperator(err.message);
  } finally {
    locating = false;
    refresh();
  }
});

async function pollState() {
  const started = now();
  try {
    const response = await api("state");
    const data = await response.json();
    if (state?.challenge !== data.challenge) confirmBox.checked = false;
    updateTask(data);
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
  setTimeout(pollState, Math.max(30, 250 - (now() - started)));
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
  setTimeout(pollCamera, Math.max(20, (cameraError ? 450 : 100) - (now() - started)));
}

if (token) {
  pollState();
  pollCamera();
  setInterval(refresh, 80);
} else {
  show("mode", "Disconnected", "bad");
  show("message", "Open the full link printed by the Prometheus launcher.");
}
