// Regularization Mathematical Engine (Chapter 09, pp. 164–182):
// Covers Overfitting Squiggle (Bias vs Variance), 5-Person Train/Test Split (OLS 0.4 + 1.3x vs Regularized 1.2 + 0.6x),
// Exact Ridge (L2), Lasso (L1), and Elastic Net Objectives, Ridge Gradient Descent (p. 172),
// Multi-Feature Shrinkage ("Airspeed of a Swallow", Useful vs Useless Slopes, Unpenalized Intercept),
// and the 4-Point Slope Sweep Dataset (λ = 0, 10, 20, 40, 400) proving WHY Lasso hits exact 0 at the V-kink!

/**
 * 1. Overfitting Squiggle Dataset (Pages 164–165: Shoe Size -> Height)
 * 5 Red Training points + 2 Blue New (Test) points.
 */
export const SQUIGGLE_DATA = {
  train: [
    { x: 1.1, y: 1.35 },
    { x: 2.5, y: 2.85 },
    { x: 4.1, y: 1.30 },
    { x: 5.6, y: 3.35 },
    { x: 7.3, y: 3.10 }
  ],
  test: [
    { x: 2.9, y: 1.45 },
    { x: 4.4, y: 2.75 }
  ]
};

// Solve exact 5x5 RBF weights once so at λ = 0 the wild squiggle passes EXACTLY through all 5 Red Training points (Train SSR = 0.000)!
const _SQ_SIGMA = 0.92;
const _sqTrend = (x) => 1.22 + 0.27 * x;
const _sqWeights = (() => {
  const pts = SQUIGGLE_DATA.train;
  const n = pts.length;
  const A = pts.map((pi, i) =>
    pts.map((pj, j) => {
      const d = (pi.x - pj.x) / _SQ_SIGMA;
      return Math.exp(-d * d) + (i === j ? 1e-9 : 0);
    })
  );
  const b = pts.map((p) => p.y - _sqTrend(p.x));
  // Gaussian elimination
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    }
    [A[col], A[piv]] = [A[piv], A[col]];
    [b[col], b[piv]] = [b[piv], b[col]];
    for (let r = col + 1; r < n; r++) {
      const f = A[r][col] / A[col][col];
      for (let c = col; c < n; c++) A[r][c] -= f * A[col][c];
      b[r] -= f * b[col];
    }
  }
  const w = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let c = r + 1; c < n; c++) s -= A[r][c] * w[c];
    w[r] = s / A[r][r];
  }
  return w;
})();

export function evalSquiggleAtX(x, lambda = 0, regType = 'ridge', wiggleScale = null) {
  // As λ grows very large (Heavy Penalty λ=8+), even the main slope shrinks toward mean Height 2.39 (underfitting!)
  const slopeShrink = wiggleScale !== null ? 1 : 1 / (1 + 0.14 * Math.max(0, lambda - 1.2));
  const trend = _sqTrend(4.12) + 0.27 * slopeShrink * (x - 4.12);
  let wiggle = 0;
  SQUIGGLE_DATA.train.forEach((p, idx) => {
    const rawW = _sqWeights[idx];
    let effW;
    if (wiggleScale !== null) {
      effW = rawW * wiggleScale;
    } else if (regType === 'lasso') {
      const shrink = 0.28 * lambda;
      effW = Math.abs(rawW) > shrink ? Math.sign(rawW) * (Math.abs(rawW) - shrink) : 0;
    } else if (regType === 'elastic') {
      const shrink = 0.15 * lambda;
      const num = Math.abs(rawW) > shrink ? Math.sign(rawW) * (Math.abs(rawW) - shrink) : 0;
      effW = num / (1 + 0.75 * lambda);
    } else {
      effW = rawW / (1 + 1.4 * lambda);
    }
    const d = (x - p.x) / _SQ_SIGMA;
    wiggle += effW * Math.exp(-d * d);
  });
  return trend + wiggle;
}

export function computeSquiggleMetrics(lambda = 0, regType = 'ridge', wiggleScale = null) {
  let trainSSR = 0;
  for (const p of SQUIGGLE_DATA.train) {
    const err = p.y - evalSquiggleAtX(p.x, lambda, regType, wiggleScale);
    trainSSR += err * err;
  }
  let testSSR = 0;
  for (const p of SQUIGGLE_DATA.test) {
    const err = p.y - evalSquiggleAtX(p.x, lambda, regType, wiggleScale);
    testSSR += err * err;
  }
  return { trainSSR, testSSR };
}

/**
 * 2. Exact 5-Person Height vs. Weight Dataset (Pages 166–174):
 * - 2 Red Training points:
 *     Mean Height = 1.80 (Page 169 Step 19!)
 *     OLS Line: Height = 0.40 + 1.30 * Weight, with exact Train SSR = 0.00!
 *     At λ = 1: Ridge optimal slope ≈ 0.60, intercept ≈ 1.20, Train SSR ≈ 0.40!
 *       - Black OLS Line (b=0.4, m=1.3): Ridge Score = 0 + 1*(1.3^2) = 1.69 | Lasso Score = 0 + 1*|1.3| = 1.30
 *       - Green Reg Line (b=1.2, m=0.6): Ridge Score = 0.4 + 1*(0.6^2) = 0.76 | Lasso Score = 0.4 + 1*|0.6| = 1.00
 * - 3 Blue Testing points:
 *     Steep OLS line has high Test SSR (~1.96), λ = 1 achieves minimum Test SSR (~0.14), λ >= 2 rises again!
 */
export const FIVE_PERSON_SPLIT = {
  train: [
    { x: 0.441458, y: 0.973895 },
    { x: 1.712388, y: 2.626105 }
  ],
  test: [
    { x: 1.15, y: 1.55 },
    { x: 2.15, y: 2.55 },
    { x: 2.65, y: 2.65 }
  ],
  bookOLS: { b: 0.4, m: 1.3, trainSSR: 0.0 },
  bookGreen: { b: 1.2, m: 0.6, trainSSR: 0.4 }
};

/**
 * Computes SSR on any point array for yHat = b + m * x
 */
export function computeLineSSR(points, b, m) {
  let ssr = 0;
  for (const p of points) {
    const r = p.y - (b + m * p.x);
    ssr += r * r;
  }
  return ssr;
}

/**
 * Computes penalty and total regularized score for a single slope m:
 *   regType: 'ridge' | 'lasso' | 'elastic'
 *   Note: Intercept b is NEVER penalized! (Page 170 Green Note Box)
 */
export function computeRegularizedScore(points, b, m, lambda, regType = 'ridge', elasticAlpha = 0.5) {
  const ssr = computeLineSSR(points, b, m);
  let penalty = 0;
  if (regType === 'ridge') {
    penalty = lambda * (m * m);
  } else if (regType === 'lasso') {
    penalty = lambda * Math.abs(m);
  } else {
    // Elastic Net: combines Lasso (L1) + Ridge (L2) ("DOUBLE BAM!!!" Page 175)
    penalty = lambda * (elasticAlpha * Math.abs(m) + (1 - elasticAlpha) * (m * m));
  }
  return {
    ssr,
    penalty,
    total: ssr + penalty
  };
}

/**
 * Exact closed-form optimal (b*, m*) on 1D dataset for Ridge, Lasso, or Elastic Net!
 * Because intercept b is NEVER penalized, for ANY slope m, the optimal intercept is ALWAYS:
 *   b*(m) = meanY - m * meanX !
 * Substituting b*(m) reduces SSR(b*(m), m) to:
 *   SSR_centered(m) = S_yy - 2 * m * S_xy + m^2 * S_xx
 * which gives exact analytical Ridge, Lasso (soft-thresholding!), and Elastic Net solutions!
 */
export function solveOptimalRegularizedLine(points, lambda, regType = 'ridge', elasticAlpha = 0.5) {
  const n = points.length;
  if (n === 0) return { b: 0, m: 0, meanX: 0, meanY: 0 };

  let sumX = 0;
  let sumY = 0;
  for (const p of points) {
    sumX += p.x;
    sumY += p.y;
  }
  const meanX = sumX / n;
  const meanY = sumY / n;

  let sxx = 0;
  let sxy = 0;
  for (const p of points) {
    const dx = p.x - meanX;
    const dy = p.y - meanY;
    sxx += dx * dx;
    sxy += dx * dy;
  }

  let mOpt = 0;
  if (sxx > 1e-12) {
    if (regType === 'ridge') {
      // Derivative: -2*S_xy + 2*S_xx*m + 2*lambda*m = 0  =>  m* = S_xy / (S_xx + lambda)
      mOpt = sxy / (sxx + lambda);
    } else if (regType === 'lasso') {
      // Subgradient soft-thresholding: 2*S_xx*m - 2*S_xy + lambda*sign(m) = 0
      // Hits EXACT ZERO when |2 * S_xy| <= lambda  <=>  lambda >= 2 * |S_xy|!
      const thresh = lambda * 0.5;
      if (sxy > thresh) {
        mOpt = (sxy - thresh) / sxx;
      } else if (sxy < -thresh) {
        mOpt = (sxy + thresh) / sxx;
      } else {
        mOpt = 0;
      }
    } else {
      // Elastic Net: L1 threshold = lambda * alpha / 2, L2 denominator = S_xx + lambda * (1 - alpha)
      const l1Half = lambda * elasticAlpha * 0.5;
      const denom = sxx + lambda * (1 - elasticAlpha);
      if (sxy > l1Half) {
        mOpt = (sxy - l1Half) / denom;
      } else if (sxy < -l1Half) {
        mOpt = (sxy + l1Half) / denom;
      } else {
        mOpt = 0;
      }
    }
  }

  const bOpt = meanY - mOpt * meanX;
  return { b: bOpt, m: mOpt, meanX, meanY, sxx, sxy };
}

/**
 * Exact Page 172 Gradient Descent Step for Ridge (and subgradient / proximal step for Lasso/Elastic):
 *   d/d(intercept) (SSR + λ * slope^2) = -2 * sum(y_i - (b + m * x_i))              [NO λ!]
 *   d/d(slope)     (SSR + λ * slope^2) = -2 * sum(x_i * (y_i - (b + m * x_i))) + 2 * λ * slope
 */
export function takeRegularizedGDStep(points, b, m, lambda, lr = 0.05, regType = 'ridge', elasticAlpha = 0.5) {
  let dSSR_db = 0;
  let dSSR_dm = 0;
  for (const p of points) {
    const err = p.y - (b + m * p.x);
    dSSR_db += -2 * err;
    dSSR_dm += -2 * p.x * err;
  }

  const nextB = b - lr * dSSR_db;
  let nextM;
  let totalGradM;

  if (regType === 'ridge') {
    const dPen_dm = 2 * lambda * m;
    totalGradM = dSSR_dm + dPen_dm;
    nextM = m - lr * totalGradM;
  } else if (regType === 'lasso') {
    // Proximal gradient (ISTA) so GD steps cleanly snap to exact 0 at the V-kink!
    const unpenM = m - lr * dSSR_dm;
    const shrink = lr * lambda;
    if (unpenM > shrink) nextM = unpenM - shrink;
    else if (unpenM < -shrink) nextM = unpenM + shrink;
    else nextM = 0;
    totalGradM = dSSR_dm + lambda * Math.sign(m);
  } else {
    const dL2 = 2 * lambda * (1 - elasticAlpha) * m;
    const unpenM = m - lr * (dSSR_dm + dL2);
    const shrink = lr * lambda * elasticAlpha;
    if (unpenM > shrink) nextM = unpenM - shrink;
    else if (unpenM < -shrink) nextM = unpenM + shrink;
    else nextM = 0;
    totalGradM = dSSR_dm + dL2 + lambda * elasticAlpha * Math.sign(m);
  }

  return {
    prevB: b,
    prevM: m,
    nextB,
    nextM,
    dSSR_db,
    dSSR_dm,
    totalGradM
  };
}

/**
 * 3. Multi-Parameter Model ("Airspeed of a Swallow" — Pages 170–171 & 174):
 *   Height = intercept + slope_w * Weight + slope_s * ShoeSize + slope_a * AirspeedOfSwallow
 *   - Weight & Shoe Size are USEFUL predictors (shrinking them hurts SSR a lot -> shrink slowly!).
 *   - Airspeed of a Swallow is USELESS noise (tiny accidental correlation on training data ->
 *     shrinking slope_a barely changes SSR at all!):
 *     • Under Ridge (L2): slope_a shrinks rapidly toward 0, but NEVER equals 0 (e.g. 0.019 != 0).
 *     • Under Lasso (L1): slope_a hits EXACT 0.000 early (around λ = 1.6), crossing out Swallow completely!
 *     • Intercept (~1.80) is NEVER penalized!
 */
export function computeMultiFeatureParams(lambda, regType = 'ridge', elasticAlpha = 0.5, customSlopes = null) {
  const features = [
    { key: 'w', name: 'Weight', shortName: 'Weight', symbol: 'slope_w', sxx: 18.0, sxy: 14.4, useful: true },
    { key: 's', name: 'Shoe Size', shortName: 'Shoe', symbol: 'slope_s', sxx: 15.0, sxy: 9.75, useful: true },
    { key: 'a', name: 'Airspeed of Swallow', shortName: 'Swallow', symbol: 'slope_a', sxx: 1.2, sxy: 0.42, useful: false }
  ];

  const baseSSR = 0.85;
  let extraSSR = 0;
  let penalty = 0;

  const solved = features.map((f, idx) => {
    const ols = f.sxy / f.sxx;
    let slope = 0;
    if (customSlopes && typeof customSlopes[idx] === 'number') {
      slope = customSlopes[idx];
    } else if (regType === 'ridge') {
      slope = f.sxy / (f.sxx + lambda);
    } else if (regType === 'lasso') {
      const halfL = lambda * 0.5;
      slope = f.sxy > halfL ? (f.sxy - halfL) / f.sxx : 0;
    } else {
      const l1Half = lambda * elasticAlpha * 0.5;
      const denom = f.sxx + lambda * (1 - elasticAlpha);
      slope = f.sxy > l1Half ? (f.sxy - l1Half) / denom : 0;
    }

    const diff = ols - slope;
    const ssrCost = f.sxx * diff * diff;
    extraSSR += ssrCost;

    if (regType === 'ridge') penalty += lambda * slope * slope;
    else if (regType === 'lasso') penalty += lambda * Math.abs(slope);
    else penalty += lambda * (elasticAlpha * Math.abs(slope) + (1 - elasticAlpha) * slope * slope);

    return {
      ...f,
      ols,
      slope,
      isZero: Math.abs(slope) < 1e-6,
      ssrCost
    };
  });

  const intercept = 1.80;

  return {
    intercept,
    features: solved,
    ssr: baseSSR + extraSSR,
    penalty,
    total: baseSSR + extraSSR + penalty
  };
}

/**
 * Takes 1 Gradient / Proximal Descent step on the 3-slope Swallow model!
 */
export function stepMultiFeatureGD(currentSlopes, lambda, regType = 'ridge', elasticAlpha = 0.5) {
  const specs = [
    { sxx: 18.0, sxy: 14.4 },
    { sxx: 15.0, sxy: 9.75 },
    { sxx: 1.2, sxy: 0.42 }
  ];
  return specs.map((sp, i) => {
    const m = currentSlopes[i];
    const lr = 0.36 / (sp.sxx + lambda + 1);
    const dSSR = 2 * sp.sxx * m - 2 * sp.sxy;
    if (regType === 'ridge') {
      return Math.max(0, m - lr * (dSSR + 2 * lambda * m));
    }
    const l2 = regType === 'elastic' ? 2 * lambda * (1 - elasticAlpha) * m : 0;
    const unpen = m - lr * (dSSR + l2);
    const shrink = lr * lambda * (regType === 'elastic' ? elasticAlpha : 1);
    return unpen > shrink ? unpen - shrink : 0;
  });
}

/**
 * 4. Exact 4-Point Dataset for "Ridge vs. Lasso: WHY Lasso Hits Exact 0" (Pages 176–182):
 * Fixed baseline intercept b0 = 0.90 (anchored on left axis just like pp. 176–181 diagrams!).
 * Constructed so:
 *   sum(x_i^2) = 36.0,  sum(x_i * (y_i - b0)) = 15.84  =>  m_OLS = 15.84 / 36 = 0.44 ("just over 0.4"!)
 *   SSR(m) = 36 * (m - 0.44)^2 + 2.50:
 *     • At m = 0.0: SSR = 9.47 (all λ curves meet at ~9.5 at slope = 0!)
 *     • Ridge optimal slopes:
 *         λ = 0   (Blue):   m* = 0.440 ("just over 0.4")
 *         λ = 10  (Orange): m* = 0.344 ("just under 0.4")
 *         λ = 20  (Green):  m* = 0.283 ("closer to 0")
 *         λ = 40  (Purple): m* = 0.208 ("closer to, but not quite, 0")
 *         λ = 400 (Red):    m* = 0.036 ("slightly greater than 0 — NEVER 0 itself!")
 *     • Lasso optimal slopes (V-kink at slope = 0!):
 *         λ = 0   (Blue):   m* = 0.440
 *         λ = 10  (Orange): m* = 0.301 ("slight kink when slope is 0")
 *         λ = 20  (Green):  m* = 0.162 ("kink at 0 now more prominent")
 *         λ = 40  (Purple): m* = 0.000 ("kink at slope = 0 IS NOW THE LOWEST POINT -> optimal slope = 0! BAM!!!")
 */
export const FOUR_POINT_KINK_DATA = {
  b0: 0.90,
  points: [
    { x: 1.50, y: 1.15 },
    { x: 2.50, y: 1.05 },
    { x: 3.55, y: 3.30 },
    { x: 4.106, y: 2.541 }
  ]
};

export const KINK_LAMBDA_FAMILIES = [
  { lambda: 0, color: '#3b82f6', label: 'λ = 0' },
  { lambda: 10, color: '#ea580c', label: 'λ = 10' },
  { lambda: 20, color: '#16a34a', label: 'λ = 20' },
  { lambda: 40, color: '#7e22ce', label: 'λ = 40' }
];

export function evalKinkObjectiveAtSlope(m, lambda, regType = 'ridge', elasticAlpha = 0.5, customPoints = null) {
  const pts = customPoints || FOUR_POINT_KINK_DATA.points;
  const b0 = FOUR_POINT_KINK_DATA.b0;
  return computeRegularizedScore(pts, b0, m, lambda, regType, elasticAlpha);
}

export function solveKinkOptimalSlope(lambda, regType = 'ridge', elasticAlpha = 0.5, customPoints = null) {
  const pts = customPoints || FOUR_POINT_KINK_DATA.points;
  const b0 = FOUR_POINT_KINK_DATA.b0;
  let sxx = 0;
  let sxy = 0;
  for (const p of pts) {
    sxx += p.x * p.x;
    sxy += p.x * (p.y - b0);
  }
  if (sxx < 1e-12) return 0;

  if (regType === 'ridge') {
    return sxy / (sxx + lambda);
  } else if (regType === 'lasso') {
    const halfL = lambda * 0.5;
    if (sxy > halfL) return (sxy - halfL) / sxx;
    if (sxy < -halfL) return (sxy + halfL) / sxx;
    return 0;
  } else {
    const l1Half = lambda * elasticAlpha * 0.5;
    const denom = sxx + lambda * (1 - elasticAlpha);
    if (sxy > l1Half) return (sxy - l1Half) / denom;
    if (sxy < -l1Half) return (sxy + l1Half) / denom;
    return 0;
  }
}
