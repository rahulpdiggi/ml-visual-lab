// 8-Chapter Sequential "Learn-by-Doing" Curriculum for Preventing Overfitting with Regularization
// Covers every single page, example, equation, and visual insight from Chapter 09 (Pages 164–182)!

export const REG_CHAPTERS = [
  {
    id: 1,
    shortTitle: '1. Overfitting',
    kicker: 'REG CHAPTER 01 · MAIN IDEAS (BIAS vs. VARIANCE)',
    title: 'When a Fancy Squiggle Overfits the Training Data!',
    body: `• The Problem: Flexible models can weave right through Red Training Data (Low Bias), yet fail terribly on Blue New Data (High Variance)!\n• The Solution: Regularization reduces sensitivity to Training Data — trading a tiny increase in Bias for a HUGE drop in Variance!\nDrag λ or click below to watch the green squiggle relax and nail the New Data!`,
    scene: {
      leftMode: 'squiggle',
      rightMode: 'cv_lambda',
      regType: 'ridge',
      lambda: 0,
      candidateSlope: 1.3,
      candidateIntercept: 0.4,
      lockOptimal: true,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'overfit_squiggle'
  },
  {
    id: 2,
    shortTitle: '2. Ridge (L2)',
    kicker: 'REG CHAPTER 02 · RIDGE / SQUARED / L2 REGULARIZATION',
    title: 'SSR + λ × slope²: Why 0.76 Beats Perfect Training Fit (1.69)!',
    body: `Split 5 people into 2 Red Training points + 3 Blue Testing points:\n• Steep Black OLS Line (0.4 + 1.3 × Weight): Fits 2 Training points perfectly (SSR = 0!), but with λ = 1 its Ridge Score = 0 + 1 × 1.3² = 1.69 — and it fails on Testing Data!\n• Flatter Green Line (1.2 + 0.6 × Weight): SSR = 0.4, Penalty = 1 × 0.6² = 0.36 → Ridge Score = 0.76 (< 1.69, Winner!) — much better on Testing Data!`,
    scene: {
      leftMode: 'line_split',
      rightMode: 'objective_slope',
      regType: 'ridge',
      lambda: 1,
      candidateSlope: 1.3,
      candidateIntercept: 0.4,
      lockOptimal: false,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'ridge_intro'
  },
  {
    id: 3,
    shortTitle: '3. λ, CV & GD',
    kicker: 'REG CHAPTER 03 · TUNING λ, CROSS-VALIDATION & GRADIENT DESCENT',
    title: 'Increasing λ → Mean Height (1.8), Cross-Validation & Derivatives!',
    body: `• As λ increases (0 → 1 → 2 → 3 → ∞), the slope shrinks closer to 0 and the y-intercept becomes the Training Mean Height (1.80)!\n• Pick λ via Cross-Validation (always testing λ = 0 too, so Ridge never performs worse than OLS!).\n• Optimize via Gradient Descent (p. 172): ∂/∂intercept has NO λ, while ∂/∂slope adds +2λ × slope!`,
    scene: {
      leftMode: 'line_split',
      rightMode: 'cv_lambda',
      regType: 'ridge',
      lambda: 1,
      candidateSlope: 1.3,
      candidateIntercept: 0.4,
      lockOptimal: false,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'lambda_cv_gd'
  },
  {
    id: 4,
    shortTitle: '4. Multi-Slopes',
    kicker: 'REG CHAPTER 04 · MULTIPLE PARAMETERS & "AIRSPEED OF A SWALLOW"',
    title: 'Useful vs. Useless Variables & Why Intercept Is NEVER Penalized!',
    body: `Model: Height = intercept + slope_w·Weight + slope_s·ShoeSize + slope_a·AirspeedOfSwallow\n• NOTE: Penalty = λ(slope_w² + slope_s² + slope_a²) NEVER includes the intercept!\n• Shrinking useful Weight or Shoe Size makes SSR spike → they shrink only a little.\n• Shrinking useless Swallow Airspeed cuts the penalty WITHOUT hurting SSR → shrinks a LOT (but in Ridge, never hits exact 0)!`,
    scene: {
      leftMode: 'multi_swallow',
      rightMode: 'cv_lambda',
      regType: 'ridge',
      lambda: 6,
      candidateSlope: 0.6,
      candidateIntercept: 1.2,
      lockOptimal: true,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'multi_swallow'
  },
  {
    id: 5,
    shortTitle: '5. Lasso (L1)',
    kicker: 'REG CHAPTER 05 · LASSO / ABSOLUTE VALUE / L1 & ELASTIC NET',
    title: 'SSR + λ × |slope|: Eliminate Useless Variables All the Way to 0!',
    body: `• Lasso replaces slope² with |slope|: at λ = 1, Black line = 0 + 1×|1.3| = 1.30 vs. Green line = 0.4 + 1×|0.6| = 1.00 (Green wins!).\n• BIG DIFFERENCE: Unlike Ridge, Lasso shrinks useless parameters (Airspeed of a Swallow!) ALL THE WAY TO EXACT 0 — removing them completely!\n• DOUBLE BAM: Ridge + Lasso are frequently combined (Elastic Net) for the best of both worlds!`,
    scene: {
      leftMode: 'multi_swallow',
      rightMode: 'cv_lambda',
      regType: 'lasso',
      lambda: 2.0,
      candidateSlope: 0.6,
      candidateIntercept: 1.2,
      lockOptimal: true,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'lasso_vs_ridge'
  },
  {
    id: 6,
    shortTitle: '6. Ridge Curves',
    kicker: 'REG CHAPTER 06 · RIDGE PARABOLAS (λ = 0, 10, 20, 40, 400)',
    title: 'Why Ridge Never Hits Zero: Smooth Parabolas Shift Asymptotically!',
    body: `Plot SSR + λ × slope² across candidate slopes (0, 0.2, 0.4, 0.6, 0.8):\n• λ = 0 (Blue): Lowest point is just over 0.4 (m* = 0.44).\n• λ = 10 (Orange → 0.34), λ = 20 (Green → 0.28), λ = 40 (Purple → 0.21): Parabola narrows and shifts toward 0.\n• Even at λ = 400 (Red!), the smooth parabola’s minimum is m* = 0.036 > 0 — NEVER 0 itself!`,
    scene: {
      leftMode: 'fan_4pt',
      rightMode: 'objective_slope',
      regType: 'ridge',
      lambda: 10,
      candidateSlope: 0.344,
      candidateIntercept: 0.90,
      lockOptimal: true,
      showLambdaFamily: true,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'ridge_parabolas'
  },
  {
    id: 7,
    shortTitle: '7. Lasso Kink = 0!',
    kicker: 'REG CHAPTER 07 · LASSO V-KINK AT 0 (λ = 0, 10, 20, 40)',
    title: 'TRIPLE BAM: Why the Sharp Kink at Slope = 0 Snaps Optimal Slope to 0!',
    body: `Now plot SSR + λ × |slope| on the exact same 4 points:\n• Because |slope| has a sharp corner at 0, λ = 10 (Orange, m* = 0.30) and λ = 20 (Green, m* = 0.16) form an increasingly sharp V-kink right at slope = 0!\n• At λ = 40 (Purple), that sharp kink at slope = 0 BECOMES THE LOWEST POINT IN THE SHAPE — locking the optimal line to exact horizontal slope = 0!`,
    scene: {
      leftMode: 'fan_4pt',
      rightMode: 'objective_slope',
      regType: 'lasso',
      lambda: 40,
      candidateSlope: 0.0,
      candidateIntercept: 0.90,
      lockOptimal: true,
      showLambdaFamily: true,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'lasso_kink'
  },
  {
    id: 8,
    shortTitle: '8. L2 vs L1 Lab',
    kicker: 'REG CHAPTER 08 · FULL SANDBOX (RIDGE vs. LASSO vs. ELASTIC NET)',
    title: 'Compare Parabola vs. V-Kink Side by Side at Any λ!',
    body: `Overlay Ridge (Smooth Parabola), Lasso (Sharp Kink at 0), and Elastic Net simultaneously!\n• Scrub λ past 31.7 and watch Lasso snap cleanly to m* = 0.000 while Ridge stays > 0.\n• Click or drag directly along the Objective Curve on the right — or tilt the line on the left — to feel how L1 vs. L2 penalties reshape optimization!`,
    scene: {
      leftMode: 'fan_4pt',
      rightMode: 'objective_dual',
      regType: 'lasso',
      lambda: 35,
      candidateSlope: 0.0,
      candidateIntercept: 0.90,
      lockOptimal: true,
      showLambdaFamily: false,
      showLambda400: false,
      revealedSlopeDots: null
    },
    calloutType: 'sandbox_dual'
  }
];
