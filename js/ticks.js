// Ticks under a slider

// Logarithmic ticks: 1, 2, ..., 9, 10, 20, ..., 90, 100, 200, ...
function logarithmicTicks(from, to) {
  const ticks = [];
  for (let decade = 10 ** Math.floor(Math.log10(from)); decade <= to; decade *= 10) {
    for (let digit = 1; digit <= 9; digit++) ticks.push(Number((digit * decade).toPrecision(6)));
  }
  return ticks.filter((value) => value >= from && value <= to);
}

function linearTicks(from, to, step) {
  const count = Math.round((to - from) / step);
  return Array.from({ length: count + 1 }, (_, i) => Number((from + i * step).toPrecision(6)));
}

// A logarithmic slider sets the decimal logarithm of the value.
// step: between linear ticks, labels: values of the ticks with a label
export function drawTicks(slider, { step, labels, unit = "", logarithmic = false }) {
  const min = Number(slider.min);
  const max = Number(slider.max);
  const values = logarithmic ? logarithmicTicks(10 ** min, 10 ** max) : linearTicks(min, max, step);
  const ticks = document.createElement("div");
  ticks.className = "ticks";
  ticks.setAttribute("aria-hidden", "true");
  for (const value of values) {
    const tick = document.createElement("span");
    const share = ((logarithmic ? Math.log10(value) : value) - min) / (max - min);
    tick.style.setProperty("--share", share.toFixed(4));
    if (labels.includes(value)) tick.textContent = `${value}${unit}`;
    ticks.append(tick);
  }
  slider.after(ticks);
}
