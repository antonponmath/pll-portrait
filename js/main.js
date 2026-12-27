import { drawOutcome, render, verticalLimit } from "./drawing.js";
import { PLL, characteristics } from "./model.js";
import { computeOscillation, computePortrait, computeTrajectory, countSlips } from "./portrait.js";
import { drawTicks } from "./ticks.js";

const plot = document.getElementById("plot");
const startHandle = document.getElementById("start");
const hint = document.getElementById("hint");
const outcome = document.getElementById("outcome");
const proportionalGain = document.getElementById("kp"); // the sliders of the gains
const integralGain = document.getElementById("ki"); // set their decimal logarithms
const unbalance = document.getElementById("unbalance");
const startTime = document.getElementById("start-time"); // in ms

let start = [-2, 0.2]; // starting point (β, ζ) of the trajectory
let startWasMoved = false;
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
  const [kp, ki] = [proportionalGain, integralGain].map((slider) => Number((10 ** slider.value).toPrecision(3)));
  pll = { ...PLL, kp, ki };
  kappa = Number(unbalance.value) / 100;
  show("kp-value", kp);
  proportionalGain.setAttribute("aria-valuetext", kp);
  show("ki-value", ki);
  integralGain.setAttribute("aria-valuetext", ki);
  show("unbalance-value", `${(100 * kappa).toFixed(1)}%`);

  const { damping, bandwidth, type } = characteristics(pll, kappa);
  show("damping", `${damping.toFixed(2)} (${type} type)`);
  show("bandwidth", `${bandwidth.toFixed(0)} Hz`);

  portrait = computePortrait(pll, kappa);
  oscillation = computeOscillation(pll, kappa);
  yLim = verticalLimit(portrait);
  start = [start[0], clamp(start[1], yLim)]; // the edge of the plot pushes the starting point
  updateTrajectory();
}

function updateTrajectory() {
  const milliseconds = Number(startTime.value);
  show("start-time-value", `${milliseconds.toFixed(1)} ms`);
  const trajectory = computeTrajectory(pll, kappa, start, oscillation, PLL.frequency * milliseconds / 1000);
  pen = render(portrait, oscillation, trajectory, yLim);
  startHandle.setAttribute("transform", `translate(${pen.toX(start[0])} ${pen.toY(start[1])})`);
  if (startWasMoved) outcome.innerHTML = drawOutcome(pen, trajectory, countSlips(trajectory));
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
drawTicks(proportionalGain, { from: 0.05, to: 0.6, labels: [0.05, 0.1, 0.2, 0.3, 0.6], logarithmic: true });
drawTicks(integralGain, { from: 1, to: 200, labels: [1, 2, 5, 10, 20, 50, 100, 200], logarithmic: true });
drawTicks(unbalance, { from: 0, to: 30, step: 1, labels: [0, 5, 10, 15, 20, 25, 30], unit: "%" });
drawTicks(startTime, { from: 0, to: 20, step: 1, labels: [0, 5, 10, 15, 20], unit: " ms" });
for (const slider of [proportionalGain, integralGain, unbalance]) {
  slider.addEventListener("input", updateParameters); // fires during dragging
}
startTime.addEventListener("input", updateTrajectory);
startHandle.addEventListener("pointerdown", grab);
startHandle.addEventListener("pointermove", drag);
updateParameters();
