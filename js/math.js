// Core mathematical engine, datasets, OLS closed-form solver, and Gradient Descent logic

export const DATASETS = {
  exam: {
    id: 'exam',
    name: 'Exam Score vs. Hours Studied',
    xLabel: 'Hours studied',
    yLabel: 'Exam score',
    xUnit: 'hrs',
    yUnit: 'pts',
    xDomain: [0, 9],
    yDomain: [38, 104],
    xTicks: [0, 2, 4, 6, 8],
    yTicks: [40, 60, 80, 100],
    initialGuess: { m: 2.9, b: 55.5 },
    // Calibrated from the reference visual lectures so x=1 gives -10 error and x=5 gives +10 error at m=2.9, b=55.5
    points: [
      { x: 0.60, y: 50.2 },
      { x: 1.00, y: 48.4 }, // pred at (2.9, 55.5) = 58.4 -> error = -10.0
      { x: 1.45, y: 55.2 },
      { x: 2.00, y: 55.6 },
      { x: 2.06, y: 57.0 },
      { x: 2.65, y: 57.2 },
      { x: 3.00, y: 62.0 },
      { x: 3.35, y: 64.3 },
      { x: 4.00, y: 68.0 },
      { x: 4.18, y: 65.1 },
      { x: 4.82, y: 74.5 },
      { x: 5.00, y: 80.0 }, // pred at (2.9, 55.5) = 70.0 -> error = +10.0
      { x: 5.60, y: 71.8 },
      { x: 6.00, y: 78.0 },
      { x: 6.30, y: 87.2 },
      { x: 6.90, y: 88.0 },
      { x: 7.00, y: 87.1 },
      { x: 7.60, y: 91.2 },
      { x: 8.00, y: 91.8 },
      { x: 8.35, y: 91.4 }
    ]
  },
  housing: {
    id: 'housing',
    name: 'Home Price vs. Living Area',
    xLabel: 'Living area (×100 sq ft)',
    yLabel: 'Price ($10k)',
    xUnit: '×100 sqft',
    yUnit: '$10k',
    xDomain: [0, 10],
    yDomain: [20, 110],
    xTicks: [0, 2, 4, 6, 8, 10],
    yTicks: [30, 50, 70, 90, 110],
    initialGuess: { m: 2.0, b: 62.0 },
    points: [
      { x: 1.1, y: 39.0 },
      { x: 1.6, y: 44.5 },
      { x: 2.2, y: 46.0 },
      { x: 2.8, y: 53.5 },
      { x: 3.3, y: 55.0 },
      { x: 3.9, y: 63.0 },
      { x: 4.4, y: 61.5 },
      { x: 5.0, y: 70.5 },
      { x: 5.6, y: 74.0 },
      { x: 6.2, y: 76.5 },
      { x: 6.8, y: 84.0 },
      { x: 7.4, y: 86.0 },
      { x: 8.1, y: 95.0 },
      { x: 8.8, y: 97.5 }
    ]
  },
  outlier: {
    id: 'outlier',
    name: 'Outlier Sensitivity Test',
    xLabel: 'Hours studied',
    yLabel: 'Exam score',
    xUnit: 'hrs',
    yUnit: 'pts',
    xDomain: [0, 9],
    yDomain: [38, 104],
    xTicks: [0, 2, 4, 6, 8],
    yTicks: [40, 60, 80, 100],
    initialGuess: { m: 6.0, b: 45.0 },
    points: [
      { x: 0.8, y: 50.0 },
      { x: 1.5, y: 54.0 },
      { x: 2.2, y: 58.5 },
      { x: 3.0, y: 63.0 },
      { x: 3.8, y: 68.0 },
      { x: 4.5, y: 72.0 },
      { x: 5.3, y: 77.0 },
      { x: 6.1, y: 81.5 },
      { x: 7.0, y: 87.0 },
      { x: 7.8, y: 92.0 },
      { x: 8.2, y: 44.0 } // Dramatic outlier pulling squared error!
    ]
  }
};

/**
 * Computes exact Ordinary Least Squares (OLS) closed-form solution:
 * m* = Cov(x, y) / Var(x), b* = mean(y) - m* * mean(x)
 */
export function computeOLS(points) {
  const n = points.length;
  if (n === 0) return { m: 0, b: 50, mse: 0, meanX: 4, meanY: 70, varX: 1, meanX2: 16 };
  if (n === 1) return { m: 0, b: points[0].y, mse: 0, meanX: points[0].x, meanY: points[0].y, varX: 1, meanX2: Math.max(1, points[0].x ** 2) };

  let sumX = 0;
  let sumY = 0;
  let sumX2 = 0;
  for (let i = 0; i < n; i++) {
    sumX += points[i].x;
    sumY += points[i].y;
    sumX2 += points[i].x * points[i].x;
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  const meanX2 = sumX2 / n;

  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = points[i].x - meanX;
    num += dx * (points[i].y - meanY);
    den += dx * dx;
  }

  const m = den > 1e-9 ? num / den : 0;
  const b = meanY - m * meanX;
  const { mse } = evaluateModel(points, m, b);

  return {
    m,
    b,
    mse,
    meanX,
    meanY,
    varX: Math.max(den / n, 0.25),
    meanX2: Math.max(meanX2, 1)
  };
}

/**
 * Evaluates predictions, residuals, signed sum, MSE, gradients, and R^2 for a given (m, b).
 *
 * Cost function:
 *   J(m, b) = (1 / N) * sum_{i=1}^N (y_i - (m * x_i + b))^2
 *
 * Partial derivatives:
 *   dJ/dm = -(2 / N) * sum_{i=1}^N x_i * (y_i - yHat_i)
 *   dJ/db = -(2 / N) * sum_{i=1}^N (y_i - yHat_i)
 */
export function evaluateModel(points, m, b) {
  const n = points.length;
  if (n === 0) {
    return {
      mse: 0,
      rmse: 0,
      signedSum: 0,
      absSum: 0,
      posSum: 0,
      negSum: 0,
      dJdm: 0,
      dJdb: 0,
      r2: 1,
      residuals: []
    };
  }

  let sqSum = 0;
  let signedSum = 0;
  let absSum = 0;
  let posSum = 0;
  let negSum = 0;
  let gradMSum = 0;
  let gradBSum = 0;
  let sumY = 0;

  const residuals = new Array(n);

  for (let i = 0; i < n; i++) {
    const { x, y } = points[i];
    const yHat = m * x + b;
    const err = y - yHat; // Positive when point is above the line
    const sq = err * err;

    sqSum += sq;
    signedSum += err;
    absSum += Math.abs(err);
    if (err >= 0) posSum += err;
    else negSum += err;

    gradMSum += -2 * x * err;
    gradBSum += -2 * err;
    sumY += y;

    residuals[i] = { index: i, x, y, yHat, err, sq };
  }

  const meanY = sumY / n;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const dy = points[i].y - meanY;
    ssTot += dy * dy;
  }

  const mse = sqSum / n;
  const r2 = ssTot > 1e-9 ? 1 - sqSum / ssTot : 1;

  return {
    mse,
    rmse: Math.sqrt(mse),
    signedSum,
    absSum,
    posSum,
    negSum,
    dJdm: gradMSum / n,
    dJdb: gradBSum / n,
    r2,
    residuals
  };
}

/**
 * Computes fast MSE only (used for 3D surface mesh & contour grid generation).
 */
export function computeMSEFast(points, m, b) {
  const n = points.length;
  if (n === 0) return 0;
  let sqSum = 0;
  for (let i = 0; i < n; i++) {
    const err = points[i].y - (m * points[i].x + b);
    sqSum += err * err;
  }
  return sqSum / n;
}

/**
 * Computes one step of Gradient Descent.
 *
 * Why `scaledMode` exists:
 * Because x lives around [0..8] (mean(x^2) ~ 26) while the intercept multiplier is 1,
 * the raw Hessian has condition number ~125 (steep in m, very flat along the valley in b).
 * - In 'scaled' mode (default for visual intuition), we normalize step sizes by the natural
 *   parameter scales (equivalent to standardizing x before GD), so both m and b converge
 *   gracefully down the 3D bowl in ~14-20 clicks!
 * - In 'raw' mode, we apply exact unconditioned m <- m - alpha * dJ/dm, b <- b - alpha * dJ/db
 *   so curious learners can observe zig-zagging in m vs slow creeping in b!
 */
export function computeGradientStep(points, m, b, learningRate, scaledMode = true, surfaceSpan = null) {
  const stats = evaluateModel(points, m, b);
  const ols = computeOLS(points);

  let alphaM, alphaB;
  if (scaledMode) {
    // Match visual parameter spans so the trajectory follows steepest descent on the 3D bowl
    const mSpan = surfaceSpan ? surfaceSpan.mRadius : 6.0;
    const bSpan = surfaceSpan ? surfaceSpan.bRadius : 28.0;
    // Normalize by approximate Hessian curvature along m and b
    const hMM = 2 * ols.meanX2;
    const hBB = 2;
    // Blend visual metric & curvature metric so alpha in [0.02 .. 0.95] maps cleanly:
    // alpha = 0.22 -> smooth 15-step descent
    // alpha = 0.78 -> dramatic valley overshoot zig-zag
    // alpha = 1.02 -> divergence!
    alphaM = learningRate * (1.0 / hMM) * 1.15;
    alphaB = learningRate * (1.0 / hBB) * (bSpan / mSpan) * 0.22;

    // Wait: let's make sure a stationary point is ONLY where dJ/dm = 0 and dJ/db = 0!
    // Notice any positive diagonal preconditioner D = diag(alphaM, alphaB) > 0 guarantees:
    //   1) Decrease of J(m, b) for small learningRate (since -g^T D g < 0 for all g != 0)
    //   2) Exact convergence to the true OLS optimum (m*, b*)!
  } else {
    // Raw unscaled learning rate (user slider 0..1 mapped to 0..0.042 since 2/lambda_max ~ 0.037)
    const rawAlpha = learningRate * 0.042;
    alphaM = rawAlpha;
    alphaB = rawAlpha;
  }

  const stepM = -alphaM * stats.dJdm;
  const stepB = -alphaB * stats.dJdb;

  // Clamp against numerical explosion when user tests Divergence preset
  const nextM = Math.max(-60, Math.min(80, m + stepM));
  const nextB = Math.max(-250, Math.min(350, b + stepB));
  const nextStats = evaluateModel(points, nextM, nextB);

  return {
    prevM: m,
    prevB: b,
    prevMSE: stats.mse,
    nextM,
    nextB,
    nextMSE: nextStats.mse,
    dJdm: stats.dJdm,
    dJdb: stats.dJdb,
    alphaM,
    alphaB,
    stepM,
    stepB
  };
}
