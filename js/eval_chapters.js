// 8-Chapter Sequential "Learn-by-Doing" Curriculum for Assessing Model Performance
// Covers every single concept from Chapter 08 (Pages 136-163):
// CV Data Split, Confusion Matrix (2x2, 3x3, Orientation Warning, Easy vs Tricky Comparison),
// Sensitivity, Specificity, Precision, Recall=Sensitivity=TPR, FPR=1-Specificity,
// Thresholds (0.50, Ebola 0.01, Strict 0.95, 10 Matrices), Step-by-Step ROC, AUC & Rectangles/Triangles,
// and Imbalanced Data + Precision-Recall Graphs!

export const EVAL_CHAPTERS = [
  {
    id: 1,
    shortTitle: '1. Split & Matrix',
    kicker: 'EVAL CHAPTER 01 · CROSS-VALIDATION & CONFUSION MATRIX',
    title: 'Naive Bayes or Logistic Regression? Test Don’t Guess!',
    body: `To predict Heart Disease without guessing which model is best upfront:\n1. Divide data into 2 blocks — optimize both models on Block 1 using Cross-Validation.\n2. Test on Block 2 and tally 4 counts in a Confusion Matrix: True Positives (TP), False Negatives (FN), False Positives (FP), and True Negatives (TN)!`,
    scene: {
      topCanvasMode: 'cv_split',
      datasetMode: 'balanced',
      matrixSource: 'preset',
      presetKey: 'heart_nb_easy',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: null,
      editableCells: false,
      rightViewMode: 'roc',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.50
    },
    calloutType: 'split_matrix'
  },
  {
    id: 2,
    shortTitle: '2. Matrix Rules',
    kicker: 'EVAL CHAPTER 02 · SIZE, ORIENTATION TRAP & COMPARISONS',
    title: 'K×K Classes, Flipped Labels Warning & Tricky Comparisons',
    body: `• Matrix Size = Number of Classes: Yes/No → 2×2; 3 Movies (Troll 2, Gore Police, Cool as Ice) → 3×3!\n• ⚠️ Orientation Warning: There is NO universal standard! Flipping Rows=Predicted & Cols=Actual swaps FN and FP — always read the labels!\n• When all 4 counts differ between models, eye-balling fails — we need metrics!`,
    scene: {
      topCanvasMode: 'cv_split',
      datasetMode: 'balanced',
      matrixSource: 'preset',
      presetKey: 'heart_nb_easy',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: null,
      editableCells: false,
      rightViewMode: 'roc',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.50
    },
    calloutType: 'matrix_rules'
  },
  {
    id: 3,
    shortTitle: '3. Sens & Spec',
    kicker: 'EVAL CHAPTER 03 · SENSITIVITY & SPECIFICITY',
    title: 'Row-Wise Rates: Catching Positives vs. Clearing Negatives',
    body: `• Sensitivity = TP / (TP + FN): % of actual Positives correctly classified (Naive Bayes: 142 / (142+29) = 0.83 = 83%).\n• Specificity = TN / (TN + FP): % of actual Negatives correctly classified (Logistic Regression: 112 / (112+20) = 0.85 = 85%).\nClick + / − inside any matrix cell to test how changing counts shifts both metrics!`,
    scene: {
      topCanvasMode: 'cv_split',
      datasetMode: 'balanced',
      matrixSource: 'preset',
      presetKey: 'heart_nb_metrics',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: 'sensitivity',
      editableCells: true,
      rightViewMode: 'roc',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.50
    },
    calloutType: 'sens_spec'
  },
  {
    id: 4,
    shortTitle: '4. Prec, Recall & FPR',
    kicker: 'EVAL CHAPTER 04 · PRECISION, RECALL (TPR) & FPR',
    title: 'Quality of Positives & The "3 Names for 1 Thing" Alert!',
    body: `• Precision = TP / (TP + FP): % of predicted Positives that are truly Positive (142 / 164 = 0.87 = 87% quality!).\n• TRIPLE UGH: Recall = Sensitivity = True Positive Rate (TPR) = TP / (TP + FN) — 3 names for the exact same thing!\n• False Positive Rate (FPR) = FP / (FP + TN) = 1 − Specificity (% of actual Negatives wrongly flagged).`,
    scene: {
      topCanvasMode: 'cv_split',
      datasetMode: 'balanced',
      matrixSource: 'preset',
      presetKey: 'heart_nb_metrics',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: 'precision',
      editableCells: true,
      rightViewMode: 'roc',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.50
    },
    calloutType: 'prec_recall_fpr'
  },
  {
    id: 5,
    shortTitle: '5. Thresholds',
    kicker: 'EVAL CHAPTER 05 · CLASSIFICATION THRESHOLDS',
    title: 'Why Stop at 0.50? Drag the Threshold Bar Yourself!',
    body: `Logistic Regression predicts P(Loves Troll 2) from Popcorn (g). At 0.50, we get 1 False Negative (p=0.27) & 1 False Positive (p=0.94). Lowering to 0.01 (like screening for Ebola!) catches 100% of Positives (0 FN) at the cost of 2 FP; raising to 0.95 gives 0 FP but 2 FN! Sweeping 0→1 gives 10 Confusion Matrices!`,
    scene: {
      topCanvasMode: 'logistic_threshold',
      datasetMode: 'balanced',
      matrixSource: 'live_threshold',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: null,
      editableCells: false,
      rightViewMode: 'roc',
      revealedCount: null, // Full ROC visible so yellow operating point rides along the curve as user drags cutoff!
      showAUCShapes: false,
      showSweetSpots: true,
      threshold: 0.50
    },
    calloutType: 'thresholds'
  },
  {
    id: 6,
    shortTitle: '6. Build ROC!',
    kicker: 'EVAL CHAPTER 06 · STEP-BY-STEP ROC GRAPH',
    title: 'Consolidate All 10 Matrices Into One ROC Curve!',
    body: `Instead of juggling 10 Confusion Matrices, plot (FPR, TPR) for every threshold from 1.0 down to 0.0! Higher Y = better TPR; further left X = lower FPR; green diagonal = random guessing (TPR = FPR). Click "Plot Next Threshold" step by step to construct the entire ROC curve yourself!`,
    scene: {
      topCanvasMode: 'logistic_threshold',
      datasetMode: 'balanced',
      matrixSource: 'live_threshold',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: null,
      editableCells: false,
      rightViewMode: 'roc',
      revealedCount: 1, // Starts at Threshold = 1.0 -> (0, 0)!
      showAUCShapes: false,
      showSweetSpots: true,
      threshold: 1.00
    },
    calloutType: 'build_roc'
  },
  {
    id: 7,
    shortTitle: '7. AUC & Geometry',
    kicker: 'EVAL CHAPTER 07 · AREA UNDER THE CURVE (AUC)',
    title: 'Compare Models with AUC — Calculated by Rectangles & Triangles!',
    body: `To compare two whole models across ALL thresholds, compute AUC (Area Under the Curve):\n• Logistic Regression AUC = 0.90 vs. Naive Bayes AUC = 0.85 → Logistic Regression wins!\n• By hand, AUC is just the sum of simple rectangles and triangles under the curve (0.500 + 0.200 + 0.100 + 0.025 + 0.025 = 0.850)!`,
    scene: {
      topCanvasMode: 'logistic_threshold',
      datasetMode: 'balanced',
      matrixSource: 'live_threshold',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: null,
      editableCells: false,
      rightViewMode: 'auc_compare',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.195
    },
    calloutType: 'auc_compare'
  },
  {
    id: 8,
    shortTitle: '8. Imbalanced & PR',
    kicker: 'EVAL CHAPTER 08 · BUT WAIT! IMBALANCED DATA & PR GRAPHS',
    title: 'When Negatives Flood the Data (TN = 200), Use Precision-Recall!',
    body: `Suppose 201 people hate Troll 2 and only 3 love it! Even with False Positives, FPR = FP / (FP + 200) stays tiny near 0 — making the ROC curve look deceptively amazing! Precision-Recall replaces FPR with Precision = TP / (TP + FP), which ignores TN and immediately reveals where False Positives explode!`,
    scene: {
      topCanvasMode: 'logistic_threshold',
      datasetMode: 'imbalanced',
      matrixSource: 'live_threshold',
      matrixMode: '2x2',
      flippedOrientation: false,
      spotlightMetric: 'precision',
      editableCells: false,
      rightViewMode: 'pr',
      revealedCount: null,
      showAUCShapes: false,
      showSweetSpots: false,
      threshold: 0.50
    },
    calloutType: 'imbalanced_pr'
  }
];
