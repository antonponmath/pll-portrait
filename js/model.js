// ---------- Parameters ----------

// Tuning of Fig. 4a-b in the paper. The page starts with a slower, more common one.
export const PLL = {
  kp: 0.483, // PI controller, proportional gain
  ki: 182, // PI controller, integral gain
  voltage: 325, // nominal voltage amplitude V, the peak of 230 V RMS
  frequency: 2 * Math.PI * 50, // grid frequency in rad/s
};

// Equation (5) in the paper. The values above give C1 ≈ 0.5, C2 ≈ 0.6 as in Fig. 4a-b.
export function coefficients({ kp, ki, voltage, frequency }) {
  return { C1: kp * voltage / frequency, C2: ki * voltage / frequency ** 2 };
}

// ---------- Characteristics of the tuning ----------

// Types of the PLL, Definition 1 in the paper
export const OSCILLATORY = "oscillatory";
export const OVERDAMPED = "overdamped";
export const TIME_VARYING = "time-varying"; // alternates between the two during a forcing period

// Damping factor, natural frequency and bandwidth (both in Hz) describe the linearized PLL under balanced voltage. Its
// closed loop from the grid phase to the PLL phase is (C1 s + C2) / (s² + C1 s + C2).
export function characteristics(pll, kappa) {
  const { C1, C2 } = coefficients(pll);
  const qFactor = Math.sqrt(C2) / C1; // equation (7)
  const damping = 1 / (2 * qFactor);
  const naturalFrequency = Math.sqrt(C2) * pll.frequency / (2 * Math.PI);
  const a = 1 + 2 * damping ** 2;
  const bandwidth = naturalFrequency * Math.sqrt(a + Math.sqrt(a ** 2 + 1)); // -3 dB
  // Equation (8): the unbalance varies the Q factor between these values
  const qMin = qFactor / Math.sqrt(1 + kappa);
  const qMax = qFactor / Math.sqrt(1 - kappa);
  const type = qMin > 1 / 2 ? OSCILLATORY : qMax < 1 / 2 ? OVERDAMPED : TIME_VARYING;
  return { damping, naturalFrequency, bandwidth, type };
}

// ---------- Model: PLL under unbalanced voltage (2), (4) ----------

// Time is normalized: the grid period is 2π, the forcing period is π
export function forcedSystem({ C1, C2 }, kappa) {
  return (t, [b, z]) => {
    const muSquared = 1 + 2 * kappa * Math.cos(2 * t) + kappa ** 2;
    const muSin = Math.sqrt(muSquared) * Math.sin(b);
    return [-C1 * muSin + z + 1 - (1 - kappa ** 2) / muSquared, -C2 * muSin];
  };
}

// ---------- Model: comparison systems (16)-(18) ----------

export const zetaPlus = (kappa) => 2 * kappa / (1 - kappa);
export const zetaMinus = (kappa) => -2 * kappa / (1 + kappa);

// Side of the comparison system. The values are the sign in front of sign(sin β) in (16a), (17a).
export const LEFT = +1;
export const RIGHT = -1;

// side: LEFT or RIGHT
export function comparisonSystem({ C1, C2 }, kappa, side) {
  const zPlus = zetaPlus(kappa);
  const zMinus = zetaMinus(kappa);
  const zTop = 2 * (1 + 2 * kappa) / (1 - kappa);
  const zBottom = 2 * (1 - 2 * kappa) / (1 + kappa);
  const lower = (z) => Math.min((z - zMinus) / (1 + kappa), (z - zPlus) / (1 - kappa)); // G(-1, z)
  const upper = (z) => { // G(+1, z)
    if (z >= zTop) return (z - zPlus) / (1 - kappa);
    if (z < zBottom) return (z - zMinus) / (1 + kappa);
    return 2 / 3 * Math.sqrt((z + 1) ** 3 / (3 * (1 - kappa ** 2)));
  };
  return (_t, [b, z]) => {
    const s = Math.sin(b);
    return [-C1 * s + (side * s < 0 ? lower(z) : upper(z)), -C2 * s];
  };
}
