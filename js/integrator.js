// Adaptive Dormand-Prince 5(4) integrator with crossing detection for planar systems

const DP_C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1];
const DP_A = [
  [],
  [1 / 5],
  [3 / 40, 9 / 40],
  [44 / 45, -56 / 15, 32 / 9],
  [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
  [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
  [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
];
const DP_E = [-71 / 57600, 0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40];

// Cubic Hermite interpolation within a step of (signed) length h, x in [0, 1]
function interpolate(y0, y1, dy0, dy1, h, x) {
  const u = 1 - x;
  return [0, 1].map((c) =>
    u * u * (1 + 2 * x) * y0[c] + x * x * (3 - 2 * x) * y1[c] + h * x * u * (u * dy0[c] - x * dy1[c]));
}

// Integrates from t = 0 to tMax, backward if tMax < 0.
// Each event is { value(state), direction, onCrossing(state, index) }: value() changes sign at the
// event, direction limits it to upward (+1) or downward (-1) crossings along the integration.
// onCrossing receives the state and its index in the trajectory, and returns true to stop.
export function integrate(rhs, initialState, tMax, events = [], { rtol = 1e-6, atol = 1e-9, maxStep = 0.05 } = {}) {
  const sign = Math.sign(tMax);
  const duration = Math.abs(tMax);
  let elapsed = 0;
  let step = Math.min(0.01, maxStep);
  let state = initialState;
  let k0 = rhs(0, state);
  const trajectory = [state];

  while (duration - elapsed > 1e-12) {
    step = Math.min(step, maxStep, duration - elapsed);
    const h = sign * step;
    const k = [k0];
    let next = state;
    for (let i = 1; i < 7; i++) {
      next = [0, 1].map((c) => state[c] + h * DP_A[i].reduce((sum, a, j) => sum + a * k[j][c], 0));
      k.push(rhs(sign * elapsed + DP_C[i] * h, next));
    }
    const scaledErrors = [0, 1].map((c) => {
      const error = h * DP_E.reduce((sum, e, j) => sum + e * k[j][c], 0);
      return error / (atol + rtol * Math.max(Math.abs(state[c]), Math.abs(next[c])));
    });
    const error = Math.hypot(...scaledErrors) / Math.SQRT2;
    if (error < 1) {
      const at = (x) => interpolate(state, next, k0, k[6], h, x);
      const crossings = [];
      for (const event of events) {
        const before = event.value(state);
        const after = event.value(next);
        const crossed = (before < 0 && after >= 0 && event.direction !== -1)
          || (before > 0 && after <= 0 && event.direction !== +1);
        if (!crossed) continue;
        let lo = 0;
        let hi = 1;
        for (let i = 0; i < 40; i++) {
          const middle = (lo + hi) / 2;
          if (event.value(at(middle)) * before > 0) lo = middle; else hi = middle;
        }
        crossings.push({ event, x: hi });
      }
      crossings.sort((a, b) => a.x - b.x);
      for (const { event, x } of crossings) {
        const crossingState = at(x);
        trajectory.push(crossingState);
        if (event.onCrossing(crossingState, trajectory.length - 1)) return trajectory;
      }
      elapsed += step;
      state = next;
      k0 = k[6]; // the last stage is the first stage of the next step
      trajectory.push(state);
    }
    step *= Math.min(10, Math.max(0.2, 0.9 * Math.max(error, 1e-10) ** -0.2));
  }
  return trajectory;
}
