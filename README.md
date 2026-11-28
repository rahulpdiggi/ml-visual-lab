# ML Visual Lab — Interactive Linear Regression & Neural Networks

An interactive, smooth-motion visual laboratory for understanding core Machine Learning concepts from the ground up — step by step.

## Interactive Modules

### 1. 📈 Linear Regression
- **Slope ($m$) & Intercept ($b$)**: Interactive rise-over-run geometry and direct line dragging.
- **Signed vs. Squared Residuals**: Visualizes why signed errors cancel ($+10 - 10 = 0$) and how geometric error squares build Mean Squared Error ($J$).
- **3D MSE Loss Surface & Contours**: Interactive rotatable 3D loss bowl $J(m, b)$, 2D topographic contours, and 1D partial-derivative tangent slices.
- **Step-by-Step Gradient Descent**: Click-by-click parameter updates with adjustable learning rate $\alpha$ (smooth, slow, overshoot zig-zag, and divergence).

### 2. 🧠 Neural Networks & Backpropagation
- **Why Neural Networks?**: Visualizes non-linear data where straight lines and S-curves fail, solved by combining hidden-layer curves into a flexible squiggle.
- **Live 1–2–1 Architecture & Activations**: Real-time signal flow across SoftPlus, ReLU, and Sigmoid activation functions.
- **Curve Decomposition**: Step-by-step forward pass combining Top Blue and Bottom Orange hidden nodes with a Final Bias shift.
- **Chain Rule & Click-by-Click Backpropagation**: Live pink SSR loss curve, analytical tangent slope, 3D neural loss surface, and animated backward gradient waves optimizing either Final Bias ($b_3$) or all 7 weights & biases simultaneously.

## Running Locally

No build step or external dependencies required. Serve the static files from the project root:

```bash
python3 -m http.server 8123
```

Then open http://127.0.0.1:8123/ in your browser.
