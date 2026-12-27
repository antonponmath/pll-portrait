// Curves and regions of the phase portrait

import { integrate } from "./integrator.js";
import { LEFT, RIGHT, coefficients, comparisonSystem, forcedSystem, zetaMinus, zetaPlus } from "./model.js";

const SADDLE_OFFSET = 1e-3;
const SLIDING_OFFSET = 1e-5;
const MAX_SEPARATRIX_LENGTH = 100; // in the (β, ζ) plane, never reached in practice
const FORCING_PERIOD = Math.PI;
const MAX_TRAJECTORY_PERIODS = 300;
const TRAJECTORY_SEGMENT = 0.1; // approximate length of the drawn segments
const MAX_TRAJECTORY_STEP = 0.15; // at least 20 points per forcing period
const MAX_SLIPS = 20; // a slow PLL can slip over a hundred times
const SETTLED_DISTANCE = 0.003; // from the steady oscillation, a few pixels at most
const NEWTON_STEP = 1e-3;
const NEWTON_TOLERANCE = 1e-7;
const MAX_NEWTON_ITERATIONS = 10;
const FAR = 100; // ζ far outside of the plot, to close the slipping regions

// Side on which a separatrix leaves the strip |β| < π in reverse time
const EXIT_LEFT = "exit left";
const EXIT_RIGHT = "exit right";
const NO_EXIT = "no exit";

// What bounds the estimate of the lock-in domain
export const TWO_SEPARATRICES = "two separatrices"; // Fig. 4a
export const ONE_SEPARATRIX = "one separatrix"; // Fig. 4b: the lower one turns back and closes the domain
export const NO_ESTIMATE = "no estimate"; // the lower separatrix never leaves the strip

// The case depends on where the lower separatrix, which starts at β = -π, leaves the strip
const LOCKIN_CASE_BY_EXIT = {
  [EXIT_RIGHT]: TWO_SEPARATRICES,
  [EXIT_LEFT]: ONE_SEPARATRIX,
  [NO_EXIT]: NO_ESTIMATE,
};

// The same curves passed with unit speed. Slowly tuned PLLs then take no more steps than fast ones.
function withUnitSpeed(system) {
  return (t, state) => {
    const [db, dz] = system(t, state);
    const speed = Math.hypot(db, dz) || 1;
    return [db / speed, dz / speed];
  };
}

// Direction dζ/dβ in which the stable separatrix approaches a saddle at (±π, zeta), from the
// linearization β' = C1 β + G' ζ, ζ' = C2 β around it. G' is the slope of G at the saddle.
function saddleSlope({ C1, C2 }, kappa, zeta) {
  const slopeG = 1 / (zeta > 0 ? 1 - kappa : 1 + kappa);
  const eigenvalue = (C1 - Math.sqrt(C1 ** 2 + 4 * C2 * slopeG)) / 2;
  return C2 / eigenvalue;
}

// Stable separatrix of a saddle at (±π, zeta), traced in reverse time.
// exit: EXIT_LEFT, EXIT_RIGHT or NO_EXIT
function separatrix(system, saddle, slope, kappa) {
  const inward = -Math.sign(saddle[0]) * SADDLE_OFFSET / Math.hypot(1, slope);
  const start = [saddle[0] + inward, saddle[1] + inward * slope];
  let exit = NO_EXIT;
  const events = [
    {
      value: ([b]) => Math.abs(b) - Math.PI,
      direction: +1,
      onCrossing: ([b]) => { exit = b < 0 ? EXIT_LEFT : EXIT_RIGHT; return true; },
    },
    { // In reverse time, solutions get stuck on the segment between A- and A+. Stop slightly
      // before it: on the segment itself the step size would shrink to zero.
      value: ([b]) => Math.abs(b) - SLIDING_OFFSET,
      direction: -1,
      onCrossing: ([, z]) => z >= zetaMinus(kappa) && z <= zetaPlus(kappa),
    },
  ];
  const points = integrate(withUnitSpeed(system), start, -MAX_SEPARATRIX_LENGTH, events);
  return { points, exit };
}

export function computePortrait(pll, kappa) {
  const C = coefficients(pll);
  const left = comparisonSystem(C, kappa, LEFT);
  const right = comparisonSystem(C, kappa, RIGHT);
  const zPlus = zetaPlus(kappa);
  const zMinus = zetaMinus(kappa);

  const slopePlus = saddleSlope(C, kappa, zPlus);
  const slopeMinus = saddleSlope(C, kappa, zMinus);
  const slipUpper = separatrix(right, [Math.PI, zPlus], slopePlus, kappa);
  const slipLower = separatrix(right, [-Math.PI, zMinus], slopeMinus, kappa);
  const lockinUpper = separatrix(left, [Math.PI, zMinus], slopeMinus, kappa);
  const lockinLower = separatrix(left, [-Math.PI, zPlus], slopePlus, kappa);
  const lockinCase = LOCKIN_CASE_BY_EXIT[lockinLower.exit];

  const slipRegions = [
    [...slipUpper.points, [-Math.PI, FAR], [Math.PI, FAR]],
    [...slipLower.points, [Math.PI, -FAR], [-Math.PI, -FAR]],
  ];
  const domain = {
    [TWO_SEPARATRICES]: [...lockinLower.points, ...lockinUpper.points],
    [ONE_SEPARATRIX]: lockinLower.points,
    [NO_ESTIMATE]: null,
  }[lockinCase];
  return { zPlus, zMinus, slipUpper, slipLower, lockinUpper, lockinLower, lockinCase, slipRegions, domain };
}

// Steady oscillation of the actual PLL near the origin, one period from t = 0. Newton's method finds
// the state that repeats after a period. Waiting for the PLL to settle would take long if it is slow.
export function computeOscillation(pll, kappa) {
  const system = forcedSystem(coefficients(pll), kappa);
  const onePeriod = (state) => integrate(system, state, FORCING_PERIOD);
  let state = [0, 0];
  for (let i = 0; ; i++) {
    const oscillation = onePeriod(state);
    const [b, z] = state;
    const [b1, z1] = oscillation.at(-1);
    const [rb, rz] = [b1 - b, z1 - z];
    if (Math.hypot(rb, rz) < NEWTON_TOLERANCE || i === MAX_NEWTON_ITERATIONS) return oscillation;
    // Jacobian of the residual [rb, rz]
    const [bb, zb] = onePeriod([b + NEWTON_STEP, z]).at(-1).map((value, k) => (value - [b1, z1][k]) / NEWTON_STEP);
    const [bz, zz] = onePeriod([b, z + NEWTON_STEP]).at(-1).map((value, k) => (value - [b1, z1][k]) / NEWTON_STEP);
    const determinant = (bb - 1) * (zz - 1) - bz * zb;
    state = [b - ((zz - 1) * rb - bz * rz) / determinant, z - ((bb - 1) * rz - zb * rb) / determinant];
  }
}

// How many times the trajectory slips over β = ±π, ±3π, ...
export function countSlips(trajectory) {
  let slips = 0;
  let center = 0; // of the current period
  for (const [b] of trajectory) {
    // The tolerance matters exactly between two centers, where rounding could put b outside of both
    while (Math.abs(b - center) > Math.PI + 1e-9) {
      center += 2 * Math.PI * Math.sign(b - center);
      slips++;
    }
  }
  return slips;
}

// Trajectory of the actual time-varying PLL until it settles on the steady oscillation or slips too often.
// startTime: normalized, the oscillation is given from t = 0
export function computeTrajectory(
  pll, kappa, start, oscillation = computeOscillation(pll, kappa), startTime = 0,
) {
  const C = coefficients(pll);
  const forced = forcedSystem(C, kappa);
  const system = (t, state) => forced(startTime + t, state);
  // The trajectory is compared with the oscillation once per period, at the same time as it starts
  const [steadyPhase, steadyZeta] = integrate(forced, oscillation[0], startTime % FORCING_PERIOD).at(-1);
  const trajectory = [start];
  const lastSlip = (2 * MAX_SLIPS - 1) * Math.PI;
  let slipsTooOften = false;
  const events = [{
    value: ([b]) => Math.abs(b) - lastSlip,
    direction: +1,
    onCrossing: () => { slipsTooOften = true; return true; },
  }];
  for (let i = 0; i < MAX_TRAJECTORY_PERIODS && !slipsTooOften; i++) {
    const [b, z] = trajectory.at(-1);
    const distance = Math.hypot(Math.sin((b - steadyPhase) / 2) * 2, z - steadyZeta); // to its closest copy
    if (distance < SETTLED_DISTANCE) break;
    const speed = Math.abs(z) + C.C1 + 3 * kappa; // approximate upper bound
    const maxStep = Math.min(MAX_TRAJECTORY_STEP, TRAJECTORY_SEGMENT / speed);
    trajectory.push(...integrate(system, [b, z], FORCING_PERIOD, events, { maxStep }).slice(1));
  }
  return trajectory;
}
