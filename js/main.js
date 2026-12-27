import { drawOutcome, render, verticalLimit } from "./drawing.js";
import { PLL, characteristics } from "./model.js";
import { computeOscillation, computePortrait, computeTrajectory, countSlips } from "./portrait.js";
import { drawTicks } from "./ticks.js";

const plot = document.getElementById("plot");
const startHandle = document.getElementById("start");
const hint = document.getElementById("hint");
const outcome = document.getElementById("outcome");
const proportionalGain = document.getElementById("kp");
const integralGain = document.getElementById("ki"); // the slider sets its decimal logarithm
const unbalance = document.getElementById("unbalance");
const startTimeSlider = document.getElementById("start-time");
const playButton = document.getElementById("play");

const FORCING_PERIOD = 10; // in ms, the starting time is within it
const PLAY_SPEED = 4; // ms of the starting time per second

// Similar to Fig. 4a-d in the paper, with rounded gains. There, kp is 0.483, ki is 182 in a, b and 12.1 in c, d.
const PRESETS = {
  a: { kp: 0.5, ki: 100, percent: 10 },
  b: { kp: 0.5, ki: 100, percent: 15 },
  c: { kp: 0.5, ki: 10, percent: 10 },
  d: { kp: 0.5, ki: 10, percent: 15 },
};

let start = [-2, 0.2]; // starting point (β, ζ) of the trajectory
let startWasMoved = false;
let startTime = 0; // of the trajectory, in ms
let animation = null; // request of the next frame while playing
let pll;
let kappa;
let portrait;
let oscillation;
let yLim; // range of ζ in the plot, does not change while the starting point is dragged
let pen; // of the last drawing
let grabOffset; // from the pointer to the starting point, in SVG units

const clamp = (value, limit) => Math.max(-limit, Math.min(limit, value));
const show = (id, text) => { document.getElementById(id).textContent = text; };

function updateParameters() {
  const kp = Number(proportionalGain.value);
  const ki = Number((10 ** integralGain.value).toPrecision(3));
  pll = { ...PLL, kp, ki };
  kappa = Number(unbalance.value) / 100;
  show("kp-value", kp);
  show("ki-value", ki);
  integralGain.setAttribute("aria-valuetext", ki);
  show("unbalance-value", `${(100 * kappa).toFixed(1)}%`);

  const { damping, naturalFrequency, bandwidth, type } = characteristics(pll, kappa);
  show("damping", `${damping.toFixed(2)} (${type} type)`);
  show("natural-frequency", `${naturalFrequency.toFixed(0)} Hz`);
  show("bandwidth", `${bandwidth.toFixed(0)} Hz`);

  portrait = computePortrait(pll, kappa);
  oscillation = computeOscillation(pll, kappa);
  yLim = verticalLimit(portrait);
  start = [start[0], clamp(start[1], yLim)]; // the edge of the plot pushes the starting point
  updateTrajectory();
}

function applyPreset({ kp, ki, percent }) {
  proportionalGain.value = kp;
  integralGain.value = Math.log10(ki);
  unbalance.value = percent;
  updateParameters();
}

function updateTrajectory() {
  show("start-time-value", `${startTime.toFixed(1)} ms`);
  const trajectory = computeTrajectory(pll, kappa, start, oscillation, PLL.frequency * startTime / 1000);
  pen = render(portrait, oscillation, trajectory, yLim);
  startHandle.setAttribute("transform", `translate(${pen.toX(start[0])} ${pen.toY(start[1])})`);
  if (startWasMoved) outcome.innerHTML = drawOutcome(pen, trajectory, countSlips(trajectory));
}

// Cycles the starting time until paused
function play() {
  let last = performance.now();
  const step = (now) => {
    const seconds = Math.min(Math.max(now - last, 0) / 1000, 0.1); // no jump after the page was hidden
    last = now;
    startTime = (startTime + PLAY_SPEED * seconds) % FORCING_PERIOD;
    startTimeSlider.value = startTime;
    updateTrajectory();
    animation = requestAnimationFrame(step);
  };
  animation = requestAnimationFrame(step);
  showPlaying(true);
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  showPlaying(false);
}

function showPlaying(playing) {
  playButton.classList.toggle("playing", playing);
  playButton.setAttribute("aria-label", playing ? "Pause" : "Play");
}

function setStartTime() {
  pause();
  startTime = Number(startTimeSlider.value);
  updateTrajectory();
}

const pointerPosition = (event) =>
  new DOMPoint(event.clientX, event.clientY).matrixTransform(plot.getScreenCTM().inverse());

function grab(event) {
  startHandle.setPointerCapture(event.pointerId);
  const { x, y } = pointerPosition(event);
  grabOffset = [pen.toX(start[0]) - x, pen.toY(start[1]) - y];
}

function drag(event) {
  if (!startHandle.hasPointerCapture(event.pointerId)) return;
  const { x, y } = pointerPosition(event);
  const [b, z] = pen.fromXY(x + grabOffset[0], y + grabOffset[1]);
  start = [clamp(b, Math.PI), clamp(z, yLim)];
  startWasMoved = true;
  hint.remove(); // for good
  updateTrajectory();
}

show("voltage", `${PLL.voltage} V`);
drawTicks(proportionalGain, { from: 0.1, to: 0.5, step: 0.02, labels: [0.1, 0.2, 0.3, 0.4, 0.5] });
drawTicks(integralGain, { from: 1, to: 100, labels: [1, 2, 5, 10, 20, 50, 100], logarithmic: true });
drawTicks(unbalance, { from: 0, to: 20, step: 1, labels: [0, 5, 10, 15, 20], unit: "%" });
drawTicks(startTimeSlider, { from: 0, to: FORCING_PERIOD, step: 0.5, labels: [0, 2, 4, 6, 8, 10] });
for (const slider of [proportionalGain, integralGain, unbalance]) {
  slider.addEventListener("input", updateParameters); // fires during dragging
}
for (const button of document.querySelectorAll(".presets button")) {
  button.addEventListener("click", () => applyPreset(PRESETS[button.value]));
}
startTimeSlider.addEventListener("input", setStartTime);
playButton.addEventListener("click", () => (animation === null ? play() : pause()));
startHandle.addEventListener("pointerdown", grab);
startHandle.addEventListener("pointermove", drag);
updateParameters();
