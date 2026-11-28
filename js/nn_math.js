// Neural Network Mathematical Engine: Forward Pass, Activation Functions, Chain Rule & Backpropagation
// Calibrated directly to the Drug Dose -> Drug Effectiveness 1-2-1 architecture:
//   Top Hidden Node (Blue):    z1 = w1 * x + b1,  a1 = act(z1),  blue  = w3 * a1
//   Bottom Hidden Node (Orange): z2 = w2 * x + b2,  a2 = act(z2),  orange = w4 * a2
//   Output (Green Squiggle):   yHat = blue + orange + b3

export const OPTIMAL_SOFTPLUS_PARAMS = {
  w1: -34.4,
  b1: 2.14,
  w3: -1.30,
  w2: -2.52,
  b2: 1.29,
  w4: 2.28,
  b3: -0.58
};

// Exact ReLU "Bent Tent Shape" parameters (matching Chapter 1 bent-shape illustration!)
export const OPTIMAL_RELU_PARAMS = {
  w1: -4.0,
  b1: 2.0,
  w3: -1.0,
  w2: -2.0,
  b2: 2.0,
  w4: 1.0,
  b3: 0.0
};

export const OPTIMAL_SIGMOID_PARAMS = {
  w1: -16.0,
  b1: 4.2,
  w3: -1.35,
  w2: -16.0,
  b2: 11.8,
  w4: 1.35,
  b3: 0.02
};

// Starting untuned 7-parameter state for "Train ALL 7 Parameters via Backprop"
export const UNTUNED_ALL7_PARAMS = {
  w1: -33.2,
  b1: 2.05,
  w3: -0.72,
  w2: -2.35,
  b2: 1.18,
  w4: 1.58,
  b3: 0.18
};

export const NN_DATASETS = {
  three_point: {
    id: 'three_point',
    name: 'Drug Dose (3 Classic Backprop Points)',
    xLabel: 'Drug Dose',
    yLabel: 'Effectiveness',
    points: [
      { x: 0.0, y: 0.0 },
      { x: 0.5, y: 1.0 },
      { x: 1.0, y: 0.0 }
    ]
  },
  clinical_clusters: {
    id: 'clinical_clusters',
    name: 'Drug Dose (Clinical Trial Clusters)',
    xLabel: 'Drug Dose',
    yLabel: 'Effectiveness',
    points: [
      { x: 0.00, y: 0.00 },
      { x: 0.006, y: 0.00 },
      { x: 0.012, y: 0.00 },
      { x: 0.47, y: 1.00 },
      { x: 0.50, y: 1.00 },
      { x: 0.53, y: 0.96 },
      { x: 0.94, y: 0.02 },
      { x: 0.97, y: 0.01 },
      { x: 1.00, y: 0.00 }
    ]
  }
};

/**
 * Numerically stable activation functions & exact derivatives
 */
export function activate(z, type = 'softplus') {
  if (type === 'relu') {
    return z > 0 ? z : 0;
  }
  if (type === 'sigmoid') {
    if (z >= 0) {
      const ez = Math.exp(-z);
      return 1 / (1 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }
  // Default: SoftPlus = ln(1 + e^z)
  if (z > 20) return z + Math.exp(-z);
  if (z < -25) return Math.exp(z);
  return Math.log(1 + Math.exp(z));
}

export function activateDeriv(z, type = 'softplus') {
  if (type === 'relu') {
    return z > 0 ? 1 : 0;
  }
  if (type === 'sigmoid') {
    const s = activate(z, 'sigmoid');
    return s * (1 - s);
  }
  // Derivative of SoftPlus ln(1 + e^z) is Sigmoid 1 / (1 + e^-z)!
  return activate(z, 'sigmoid');
}

/**
 * Computes full step-by-step forward pass at a single input Dose x.
 */
export function forwardSingle(x, params, actType = 'softplus') {
  const z1 = params.w1 * x + params.b1;
  const a1 = activate(z1, actType);
  const blue = params.w3 * a1;

  const z2 = params.w2 * x + params.b2;
  const a2 = activate(z2, actType);
  const orange = params.w4 * a2;

  const preBiasSum = blue + orange;
  const yHat = preBiasSum + params.b3;

  return {
    x,
    z1,
    a1,
    blue,
    z2,
    a2,
    orange,
    preBiasSum,
    yHat
  };
}

/**
 * Evaluates SSR (Sum of Squared Residuals), MSE, per-point predictions/residuals,
 * and exact analytical Chain Rule gradients for ALL 7 parameters!
 *
 * SSR = sum_{i=1}^n (Observed_i - Predicted_i)^2
 * d(SSR)/d(Predicted_i) = -2 * (Observed_i - Predicted_i)
 */
export function evaluateNN(points, params, actType = 'softplus') {
  const n = points.length;
  const grads = { w1: 0, b1: 0, w3: 0, w2: 0, b2: 0, w4: 0, b3: 0 };
  if (n === 0) {
    return { ssr: 0, mse: 0, grads, details: [] };
  }

  let ssr = 0;
  const details = new Array(n);

  for (let i = 0; i < n; i++) {
    const { x, y } = points[i];
    const fwd = forwardSingle(x, params, actType);
    const err = y - fwd.yHat; // Observed - Predicted
    const sq = err * err;
    ssr += sq;

    // Chain Rule factor 1: d(SSR_i) / d(Predicted_i)
    const dSSR_dPred = -2 * err;

    // Output layer gradients (d(Predicted)/d(b3) = 1, d(Predicted)/d(w3) = a1, d(Predicted)/d(w4) = a2)
    grads.b3 += dSSR_dPred * 1;
    grads.w3 += dSSR_dPred * fwd.a1;
    grads.w4 += dSSR_dPred * fwd.a2;

    // Hidden layer Chain Rule: d(SSR_i)/d(z1) = d(SSR_i)/d(Pred) * w3 * act'(z1)
    const da1_dz1 = activateDeriv(fwd.z1, actType);
    const dSSR_dz1 = dSSR_dPred * params.w3 * da1_dz1;
    grads.w1 += dSSR_dz1 * x;
    grads.b1 += dSSR_dz1 * 1;

    const da2_dz2 = activateDeriv(fwd.z2, actType);
    const dSSR_dz2 = dSSR_dPred * params.w4 * da2_dz2;
    grads.w2 += dSSR_dz2 * x;
    grads.b2 += dSSR_dz2 * 1;

    details[i] = {
      ...fwd,
      y,
      err,
      sq,
      dSSR_dPred,
      da1_dz1,
      da2_dz2
    };
  }

  return {
    ssr,
    mse: ssr / n,
    grads,
    details
  };
}

/**
 * Fast SSR computation for 1D loss curves and 3D loss surface meshes.
 */
export function computeSSRFast(points, params, actType = 'softplus') {
  let ssr = 0;
  for (let i = 0; i < points.length; i++) {
    const { x, y } = points[i];
    const a1 = activate(params.w1 * x + params.b1, actType);
    const a2 = activate(params.w2 * x + params.b2, actType);
    const yHat = params.w3 * a1 + params.w4 * a2 + params.b3;
    const err = y - yHat;
    ssr += err * err;
  }
  return ssr;
}

/**
 * Performs one step of Backpropagation + Gradient Descent:
 * - mode === 'b3_only': Optimizes ONLY Final Bias b3 using exact textbook Step Size = (dSSR/db3) * lr
 *   (At b3 = 0.0 and lr = 0.1, dSSR/db3 = 3.54 -> Step Size = 0.354 -> New b3 = -0.354!)
 * - mode === 'output_layer': Optimizes w3, w4, and b3 simultaneously!
 * - mode === 'all7': Optimizes ALL 7 parameters (w1, b1, w3, w2, b2, w4, b3) simultaneously!
 */
export function stepBackprop(points, params, learningRate = 0.1, mode = 'b3_only', actType = 'softplus') {
  const before = evaluateNN(points, params, actType);
  const nextParams = { ...params };
  const g = before.grads;
  // Normalize by 3/N when dataset has > 3 points so lr=0.10 keeps exact textbook behavior on 3 points
  // and doesn't unexpectedly overshoot on the 9-point Clinical Trial dataset!
  const nScale = 3 / Math.max(3, points.length);
  const effLR = learningRate * nScale;

  if (mode === 'b3_only') {
    const stepSize = g.b3 * effLR;
    nextParams.b3 = clamp(params.b3 - stepSize, -4.0, 4.0);
  } else if (mode === 'output_layer') {
    nextParams.b3 = clamp(params.b3 - g.b3 * effLR, -4.0, 4.0);
    nextParams.w3 = clamp(params.w3 - g.w3 * effLR * 0.85, -8.0, 8.0);
    nextParams.w4 = clamp(params.w4 - g.w4 * effLR * 0.85, -8.0, 8.0);
  } else {
    // Full 7-parameter Backpropagation across Input->Hidden and Hidden->Output layers!
    // Normalized per-layer step scales so all 7 parameters descend smoothly without Step-1 overshoot
    const clip = (val, maxAbs = 12) => Math.max(-maxAbs, Math.min(maxAbs, val));
    nextParams.b3 = clamp(params.b3 - clip(g.b3) * effLR * 0.55, -4.5, 4.5);
    nextParams.w3 = clamp(params.w3 - clip(g.w3) * effLR * 0.52, -8.0, 8.0);
    nextParams.w4 = clamp(params.w4 - clip(g.w4) * effLR * 0.58, -8.0, 8.0);
    nextParams.b1 = clamp(params.b1 - clip(g.b1) * effLR * 0.45, -10.0, 10.0);
    nextParams.b2 = clamp(params.b2 - clip(g.b2) * effLR * 0.55, -10.0, 10.0);
    nextParams.w1 = clamp(params.w1 - clip(g.w1, 18) * effLR * 1.35, -55.0, 20.0);
    nextParams.w2 = clamp(params.w2 - clip(g.w2, 18) * effLR * 0.95, -20.0, 20.0);
  }

  const after = evaluateNN(points, nextParams, actType);

  return {
    prevParams: { ...params },
    nextParams,
    prevSSR: before.ssr,
    nextSSR: after.ssr,
    grads: g,
    detailsBefore: before.details,
    detailsAfter: after.details,
    stepB3: nextParams.b3 - params.b3
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
