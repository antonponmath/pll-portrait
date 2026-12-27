import { Y_LIM, drawOutcome, render } from "./drawing.js";
import { PLL, characteristics, coefficients } from "./model.js";
import { computeOscillation, computePortrait, computeTrajectory, countSlips } from "./portrait.js";

const plot = document.getElementById("plot");
const startHandle = document.getElementById("start");
const hint = document.getElementById("hint");
const outcome = document.getElementById("outcome");
const proportionalGain = document.getElementById("kp");
const integralGain = document.getElementById("ki"); // the slider sets its decimal logarithm
const unbalance = document.getElementById("unbalance");

let start = [-2, 0.8]; // starting point (β, ζ) of the trajectory
let startWasMoved = false;
let pll;
let kappa;
let portrait;
let oscillation;
let pen; // of the last drawing
let grabOffset; // from the pointer to the starting point, in SVG units

const show = (id, text) => { document.getElementById(id).textContent = text; };

function updateParameters() {
  const kp = Number(proportionalGain.value);
  const ki = Number((10 ** Number(integralGain.value)).toPrecision(3));
  pll = { ...PLL, kp, ki };
  kappa = Number(unbalance.value) / 100;
  show("kp-value", kp.toFixed(3));
  show("ki-value", ki);
  integralGain.setAttribute("aria-valuetext", ki);
  show("unbalance-value", `${(100 * kappa).toFixed(1)}%`);

  const { C1, C2 } = coefficients(pll);
  const { qFactor, damping, bandwidth, type } = characteristics(pll, kappa);
  show("c1", C1.toFixed(2));
  show("c2", C2.toPrecision(2));
  show("q-factor", qFactor.toFixed(2));
  show("type", type);
  show("bandwidth", `${bandwidth.toFixed(0)} Hz`);
  show("damping", damping.toFixed(2));

  portrait = computePortrait(pll, kappa);
  oscillation = computeOscillation(pll, kappa);
  updateTrajectory();
}

function updateTrajectory() {
  const trajectory = computeTrajectory(pll, kappa, start, oscillation);
  pen = render(portrait, oscillation, trajectory);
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
  const clamp = (value, limit) => Math.max(-limit, Math.min(limit, value));
  start = [clamp(b, Math.PI), clamp(z, Y_LIM)];
  startWasMoved = true;
  hint.remove(); // for good
  updateTrajectory();
}

show("voltage", `${PLL.voltage} V`);
for (const slider of [proportionalGain, integralGain, unbalance]) {
  slider.addEventListener("input", updateParameters); // fires during dragging
}
startHandle.addEventListener("pointerdown", grab);
startHandle.addEventListener("pointermove", drag);
updateParameters();
