// Model Performance Evaluation Engine:
// Confusion Matrices (2x2 & 3x3), Sensitivity/Recall/TPR, Specificity, Precision, FPR,
// Threshold Classification on Logistic Regression, Step-by-Step ROC, Geometric AUC, and Precision-Recall!

/**
 * Preset Confusion Matrices from the Heart Disease & Movie chapters
 */
export const MATRIX_PRESETS = {
  // Easy comparison (Pages 138 & 142 Step 6): FN=22 and FP=29 are identical!
  heart_nb_easy: {
    name: 'Naive Bayes (Block 2 Test)',
    labels: ['Has Heart Disease (Yes)', 'No Heart Disease (No)'],
    shortLabels: ['Yes', 'No'],
    tp: 142,
    fn: 22,
    fp: 29,
    tn: 110
  },
  heart_lr_easy: {
    name: 'Logistic Regression (Block 2 Test)',
    labels: ['Has Heart Disease (Yes)', 'No Heart Disease (No)'],
    shortLabels: ['Yes', 'No'],
    tp: 137,
    fn: 22,
    fp: 29,
    tn: 115
  },
  // Tricky comparison (Pages 142-144): All 4 cells differ -> motivates Sensitivity, Specificity & Precision!
  // Sensitivity(NB) = 142 / (142 + 29) = 0.8304 (0.83)
  // Precision(NB)   = 142 / (142 + 22) = 0.8659 (0.87)
  heart_nb_metrics: {
    name: 'Naive Bayes (Heart Disease)',
    labels: ['Has Heart Disease (Yes)', 'No Heart Disease (No)'],
    shortLabels: ['Yes', 'No'],
    tp: 142,
    fn: 29,
    fp: 22,
    tn: 110
  },
  // Specificity(LR) = 112 / (112 + 20) = 0.8485 (0.85)
  heart_lr_metrics: {
    name: 'Logistic Regression (Heart Disease)',
    labels: ['Has Heart Disease (Yes)', 'No Heart Disease (No)'],
    shortLabels: ['Yes', 'No'],
    tp: 139,
    fn: 32,
    fp: 20,
    tn: 112
  }
};

/**
 * 3x3 Multi-Class Confusion Matrix Example (Page 140: Favorite Movie)
 */
export const MULTICLASS_MOVIE_MATRIX = {
  classes: ['Troll 2', 'Gore Police', 'Cool as Ice'],
  // rows = Actual, cols = Predicted
  counts: [
    [142, 22, 9],
    [29, 110, 14],
    [8, 17, 95]
  ]
};

/**
 * Exact 9-person "Loves Troll 2" vs "Popcorn (g)" Logistic Regression dataset
 * reverse-engineered from Pages 147-156 so EVERY single one of the 10 thresholds:
 *   [1.00, 0.975, 0.965, 0.95, 0.87, 0.50, 0.195, 0.0645, 0.007, 0.00]
 * produces the EXACT Confusion Matrix and ROC point from the book,
 * including the p=0.94 False Positive and p=0.27 False Negative at Threshold=0.50,
 * and exact AUC = 0.90!
 */
export const TROLL2_BALANCED_9 = [
  { id: 1, x: 7, prob: 0.005, actual: 0, note: 'Does Not Love Troll 2 (p=0.005)' },
  { id: 2, x: 12, prob: 0.009, actual: 0, note: 'Does Not Love Troll 2 (p=0.009)' },
  { id: 3, x: 28, prob: 0.120, actual: 0, note: 'Does Not Love Troll 2 (p=0.12)' },
  { id: 4, x: 37, prob: 0.270, actual: 1, note: 'Loves Troll 2! (p=0.27 → FN at 0.5)' },
  { id: 5, x: 52, prob: 0.800, actual: 1, note: 'Loves Troll 2 (p=0.80)' },
  { id: 6, x: 61, prob: 0.940, actual: 0, note: 'Does Not Love Troll 2! (p=0.94 → FP at 0.5)' },
  { id: 7, x: 70, prob: 0.960, actual: 1, note: 'Loves Troll 2 (p=0.96)' },
  { id: 8, x: 80, prob: 0.970, actual: 1, note: 'Loves Troll 2 (p=0.97)' },
  { id: 9, x: 91, prob: 0.980, actual: 1, note: 'Loves Troll 2 (p=0.98)' }
];

/**
 * The 10 canonical thresholds from Page 151 (ordered from 1.0 down to 0.0 for building ROC from (0,0) to (1,1))
 */
export const CANONICAL_THRESHOLDS = [
  1.0,
  0.975,
  0.965,
  0.95,
  0.87,
  0.50,
  0.195,
  0.0645,
  0.007,
  0.0
];

/**
 * Naive Bayes ROC Curve points on the same 9-person test set (Pages 158-159)
 * Includes two diagonal segments from tied scores, yielding exact AUC = 0.850:
 *   Rectangles: 0.500 + 0.200 + 0.100 = 0.800
 *   Triangles:  0.025 + 0.025         = 0.050
 *   Total AUC                         = 0.850!
 */
export const NAIVE_BAYES_ROC_POINTS = [
  { fpr: 0.00, tpr: 0.0, threshold: 1.00 },
  { fpr: 0.00, tpr: 0.2, threshold: 0.96 },
  { fpr: 0.00, tpr: 0.4, threshold: 0.91 },
  { fpr: 0.25, tpr: 0.6, threshold: 0.78 }, // Tied pair -> diagonal triangle 1/2 * 0.25 * 0.2 = 0.025!
  { fpr: 0.25, tpr: 0.8, threshold: 0.55 },
  { fpr: 0.50, tpr: 1.0, threshold: 0.30 }, // Tied pair -> diagonal triangle 1/2 * 0.25 * 0.2 = 0.025!
  { fpr: 0.75, tpr: 1.0, threshold: 0.12 },
  { fpr: 1.00, tpr: 1.0, threshold: 0.00 }
];

export const NAIVE_BAYES_AUC_SHAPES = [
  { type: 'rect', x0: 0.50, x1: 1.00, y0: 0.0, y1: 1.0, area: 0.500, label: '0.5 × 1.0 = 0.500' },
  { type: 'rect', x0: 0.25, x1: 0.50, y0: 0.0, y1: 0.8, area: 0.200, label: '0.25 × 0.8 = 0.200' },
  { type: 'rect', x0: 0.00, x1: 0.25, y0: 0.0, y1: 0.4, area: 0.100, label: '0.25 × 0.4 = 0.100' },
  { type: 'tri', x0: 0.00, x1: 0.25, y0: 0.4, y1: 0.6, area: 0.025, label: '½ × 0.25 × 0.2 = 0.025' },
  { type: 'tri', x0: 0.25, x1: 0.50, y0: 0.8, y1: 1.0, area: 0.025, label: '½ × 0.25 × 0.2 = 0.025' }
];

/**
 * Generates the Imbalanced "Troll 2" dataset (Pages 161-162):
 *   3 Actual Positives + 201 Actual Negatives!
 *   At Threshold = 0.50: TP = 3, FN = 0, FP = 1, TN = 200!
 *   Notice FPR = 1 / 201 = 0.005 (barely budges above 0!), while Precision drops rapidly as threshold lowers!
 */
export function buildImbalancedDataset() {
  const samples = [
    // 3 Actual Positives above 0.5
    { id: 1, x: 58, prob: 0.82, actual: 1, note: 'True Troll 2 Fan (p=0.82)' },
    { id: 2, x: 74, prob: 0.94, actual: 1, note: 'True Troll 2 Fan (p=0.94)' },
    { id: 3, x: 88, prob: 0.98, actual: 1, note: 'True Troll 2 Fan (p=0.98)' },
    // 1 high-scoring False Positive above 0.5 (so at 0.5: TP=3, FN=0, FP=1, TN=200!)
    { id: 4, x: 65, prob: 0.88, actual: 0, note: 'False Positive at 0.5 (p=0.88)' }
  ];

  // 200 Actual Negatives spread across probabilities < 0.50 (up to p ≈ 0.471 so TN=200 at T=0.50!)
  for (let i = 0; i < 200; i++) {
    const t = i / 199;
    const x = 4 + t * 41.2;
    const prob = 1 / (1 + Math.exp(-(0.145 * (x - 46))));
    samples.push({
      id: 5 + i,
      x,
      prob,
      actual: 0,
      isBulkNegative: true
    });
  }

  return samples;
}

export const TROLL2_IMBALANCED_204 = buildImbalancedDataset();

/**
 * Smooth Logistic S-curve function aligned visually with the dataset's (x, prob) pairs
 */
export function logisticCurveProb(x, imbalanced = false) {
  if (imbalanced) {
    return 1 / (1 + Math.exp(-(0.145 * (x - 46))));
  }
  return 1 / (1 + Math.exp(-(0.132 * (x - 44.2))));
}

/**
 * Computes all classification metrics from { tp, fn, fp, tn }.
 */
export function computeMetricsFromCounts({ tp, fn, fp, tn }) {
  const actualPos = tp + fn;
  const actualNeg = fp + tn;
  const predPos = tp + fp;
  const total = actualPos + actualNeg;

  const sensitivity = actualPos > 0 ? tp / actualPos : 0; // = Recall = TPR!
  const specificity = actualNeg > 0 ? tn / actualNeg : 0;
  const fpr = actualNeg > 0 ? fp / actualNeg : 0; // = 1 - Specificity!
  // Convention: when TP=0 and FP=0 (threshold=1), limit of Precision at highest score is 1.0
  const precision = predPos > 0 ? tp / predPos : 1.0;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const f1 = precision + sensitivity > 0 ? (2 * precision * sensitivity) / (precision + sensitivity) : 0;

  return {
    tp,
    fn,
    fp,
    tn,
    total,
    actualPos,
    actualNeg,
    predPos,
    sensitivity,
    recall: sensitivity,
    tpr: sensitivity,
    specificity,
    fpr,
    precision,
    accuracy,
    f1
  };
}

/**
 * Classifies a list of { prob, actual } samples using rule:
 *   - threshold >= 1.0 -> everyone predicted Negative (0)
 *   - threshold <= 0.0 -> everyone predicted Positive (1)
 *   - otherwise: predicted Positive if prob > threshold!
 */
export function classifyAtThreshold(samples, threshold) {
  let tp = 0;
  let fn = 0;
  let fp = 0;
  let tn = 0;

  const classified = samples.map((s) => {
    let pred;
    if (threshold >= 1.0) pred = 0;
    else if (threshold <= 0.0) pred = 1;
    else pred = s.prob > threshold ? 1 : 0;

    let outcome;
    if (s.actual === 1 && pred === 1) {
      tp++;
      outcome = 'TP';
    } else if (s.actual === 1 && pred === 0) {
      fn++;
      outcome = 'FN';
    } else if (s.actual === 0 && pred === 1) {
      fp++;
      outcome = 'FP';
    } else {
      tn++;
      outcome = 'TN';
    }

    return { ...s, pred, outcome };
  });

  const metrics = computeMetricsFromCounts({ tp, fn, fp, tn });
  return {
    threshold,
    ...metrics,
    classified
  };
}

/**
 * Computes full ROC & Precision-Recall curves across sorted unique thresholds,
 * plus exact trapezoidal AUC!
 */
export function computeCurvesAndAUC(samples, customThresholds = null) {
  let thresholds;
  if (customThresholds) {
    thresholds = customThresholds;
  } else {
    const uniqueProbs = Array.from(new Set(samples.map((s) => s.prob))).sort((a, b) => b - a);
    thresholds = [1.0];
    for (let i = 0; i < uniqueProbs.length; i++) {
      const nextP = i + 1 < uniqueProbs.length ? uniqueProbs[i + 1] : 0;
      thresholds.push((uniqueProbs[i] + nextP) * 0.5);
    }
    thresholds.push(0.0);
  }

  const points = thresholds.map((t) => {
    const res = classifyAtThreshold(samples, t);
    return {
      threshold: t,
      fpr: res.fpr,
      tpr: res.tpr,
      recall: res.recall,
      precision: res.precision,
      tp: res.tp,
      fn: res.fn,
      fp: res.fp,
      tn: res.tn
    };
  });

  const auc = computeTrapezoidalAUC(points);
  return { points, auc };
}

export function computeTrapezoidalAUC(rocPoints) {
  let area = 0;
  for (let i = 1; i < rocPoints.length; i++) {
    const dx = rocPoints[i].fpr - rocPoints[i - 1].fpr;
    const avgY = (rocPoints[i].tpr + rocPoints[i - 1].tpr) * 0.5;
    area += dx * avgY;
  }
  return area;
}
