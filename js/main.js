import { MIN_Y_LIM, drawOutcome, render } from "./drawing.js";
import { PLL, coefficients } from "./model.js";
import { computeOscillation, computePortrait, computeTrajectory, hasSlipped } from "./portrait.js";

const plot = document.getElementById("plot");
const startHandle = document.getElementById("start");
const hint = document.getElementById("hint");
const outcome = document.getElementById("outcome");
const unbalance = document.getElementById("unbalance");

let start = [-2, 0.8]; // starting point (β, ζ) of the trajectory
let startWasMoved = false;
let kappa;
let portrait;
let oscillation;
let pen; // of the last drawing
let grabOffset; // from the pointer to the starting point, in SVG units

function updateUnbalance() {
  const percent = Number(unbalance.value);
  document.getElementById("unbalance-value").textContent = `${percent.toFixed(1)}%`;
  kappa = percent / 100;
  portrait = computePortrait(PLL, kappa);
  oscillation = computeOscillation(PLL, kappa);
  updateTrajectory();
}

function updateTrajectory() {
  const trajectory = computeTrajectory(PLL, kappa, start);
  pen = render(portrait, oscillation, trajectory);
  startHandle.setAttribute("transform", `translate(${pen.toX(start[0])} ${pen.toY(start[1])})`);
  if (startWasMoved) outcome.innerHTML = drawOutcome(pen, trajectory, hasSlipped(trajectory));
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
  start = [clamp(b, Math.PI), clamp(z, MIN_Y_LIM)];
  startWasMoved = true;
  hint.remove(); // for good
  updateTrajectory();
}

const { C1, C2 } = coefficients(PLL);
document.getElementById("parameters").innerHTML =
  `K<sub>p</sub> = ${PLL.kp}, K<sub>i</sub> = ${PLL.ki}, V = ${PLL.voltage}: C<sub>1</sub> = ${C1.toFixed(2)}, C<sub>2</sub> = ${C2.toFixed(2)}`;
unbalance.addEventListener("input", updateUnbalance); // fires during dragging
startHandle.addEventListener("pointerdown", grab);
startHandle.addEventListener("pointermove", drag);
updateUnbalance();
