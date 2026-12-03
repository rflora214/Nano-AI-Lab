// Activation functions and their derivatives.
//
// `df(z, a)` is the derivative with respect to the pre-activation z, given z and a = f(z).
// `exact: true` marks functions built only from +, -, *, / and comparisons; their results are
// bit-identical in every JavaScript engine. tanh and sigmoid use Math.tanh / Math.exp, whose last
// bit may differ between engines (all V8-based runtimes, Chrome / Edge / Brave / Node, agree).
//
// `step` has zero derivative everywhere (undefined at 0): it can be evolved but not trained by
// backpropagation.

export const ACTIVATIONS = Object.freeze({
  linear: { code: 0, f: (z) => z, df: () => 1, exact: true },
  tanh: { code: 1, f: (z) => Math.tanh(z), df: (z, a) => 1 - a * a, exact: false },
  sigmoid: { code: 2, f: (z) => 1 / (1 + Math.exp(-z)), df: (z, a) => a * (1 - a), exact: false },
  relu: { code: 3, f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0), exact: true },
  leakyRelu: { code: 4, f: (z) => (z > 0 ? z : 0.01 * z), df: (z) => (z > 0 ? 1 : 0.01), exact: true },
  softsign: { code: 5, f: (z) => z / (1 + Math.abs(z)), df: (z) => 1 / (1 + Math.abs(z)) ** 2, exact: true },
  step: { code: 6, f: (z) => (z > 0 ? 1 : 0), df: () => 0, exact: true },
});

export const ACTIVATION_NAMES = Object.freeze(Object.keys(ACTIVATIONS));

export function getActivation(name) {
  const a = ACTIVATIONS[name];
  if (!a) throw new Error(`Unknown activation "${name}". Available: ${ACTIVATION_NAMES.join(', ')}`);
  return a;
}

/** Inlined activation by numeric code (hot path of the forward pass). */
export function activate(code, z) {
  switch (code) {
    case 0: return z;
    case 1: return Math.tanh(z);
    case 2: return 1 / (1 + Math.exp(-z));
    case 3: return z > 0 ? z : 0;
    case 4: return z > 0 ? z : 0.01 * z;
    case 5: return z / (1 + (z < 0 ? -z : z));
    case 6: return z > 0 ? 1 : 0;
    default: throw new Error(`Unknown activation code ${code}`);
  }
}
