import { render } from "./drawing.js";
import { PLL, coefficients } from "./model.js";
import { computePortrait } from "./portrait.js";

function update() {
  const percent = Number(document.getElementById("unbalance").value);
  document.getElementById("unbalance-value").textContent = `${percent.toFixed(1)}%`;
  render(computePortrait(PLL, percent / 100));
}

const { C1, C2 } = coefficients(PLL);
document.getElementById("parameters").innerHTML =
  `K<sub>p</sub> = ${PLL.kp}, K<sub>i</sub> = ${PLL.ki}, V = ${PLL.voltage}: C<sub>1</sub> = ${C1.toFixed(2)}, C<sub>2</sub> = ${C2.toFixed(2)}`;
document.getElementById("unbalance").addEventListener("input", update); // fires during dragging
update();
