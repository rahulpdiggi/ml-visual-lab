// Left-Column Interactive Canvas Renderers for Tab 4: Preventing Overfitting with Regularization
// 1. RegFitCanvasRenderer:
//    - 'squiggle': Overfitting Squiggle vs Regularized Curve on 5 Red Train + 2 Blue New Data points (pp. 164–165)
//    - 'line_split': 2 Red Train + 3 Blue Test points, Black OLS (0.4 + 1.3x) vs Regularized Green Line, Grab-Near-Line Drag!
//    - 'multi_swallow': Weight, Shoe Size & "Airspeed of a Swallow" Shrinkage Paths + Clickable Parameter Cards!
//    - 'fan_4pt': 4-Point Dataset with Candidate Slope Fan & λ = 0, 10, 20, 40, 400 Optimal Lines (pp. 176–182)
// 2. RegBreakdownCanvasRenderer:
//    - Auto-fit text, clickable Score Comparison Bars (1.69 vs 0.76 Ridge | 1.30 vs 1.00 Lasso), & Swallow Cross-Out Equation!

import {
  SQUIGGLE_DATA,
  evalSquiggleAtX,
  FIVE_PERSON_SPLIT,
  FOUR_POINT_KINK_DATA,
  KINK_LAMBDA_FAMILIES,
  computeRegularizedScore,
  computeMultiFeatureParams,
  solveKinkOptimalSlope
} from './reg_math.js';
import { getCanvasPalette } from './theme.js';

export class RegFitCanvasRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 620;
    this.height = 250;
    this.padding = { top: 26, right: 24, bottom: 36, left: 50 };

    this.dragMode = null; // 'line' | 'swallow_lambda' | null
    this.hoveredPt = null;
    this.swallowCards = [];
    this.hoveredCard = null;

    this._setupInteraction();
    this.resize();
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = r.width;
    this.height = r.height;
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
  }

  getPlotRect(customRightPad = null) {
    const rPad = customRightPad !== null ? customRightPad : this.padding.right;
    return {
      x: this.padding.left,
      y: this.padding.top,
      w: Math.max(50, this.width - this.padding.left - rPad),
      h: Math.max(50, this.height - this.padding.top - this.padding.bottom)
    };
  }

  _distToActiveLinePx(pos) {
    const st = this.lastState;
    if (!st) return Infinity;
    const plot = this.getPlotRect();
    if (pos.x < plot.x - 10 || pos.x > plot.x + plot.w + 10 || pos.y < plot.y - 10 || pos.y > plot.y + plot.h + 10) {
      return Infinity;
    }

    if (st.mode === 'line_split') {
      const x1 = plot.x;
      const y1 = plot.y + plot.h - (st.candidateB / 4.0) * plot.h;
      const x2 = plot.x + plot.w;
      const y2 = plot.y + plot.h - ((st.candidateB + st.candidateM * 3.0) / 4.0) * plot.h;
      return pointToSegmentDist(pos.x, pos.y, x1, y1, x2, y2);
    }

    if (st.mode === 'fan_4pt') {
      const b0 = FOUR_POINT_KINK_DATA.b0;
      const x1 = plot.x;
      const y1 = plot.y + plot.h - (b0 / 4.2) * plot.h;
      const x2 = plot.x + plot.w;
      const y2 = plot.y + plot.h - ((b0 + st.candidateM * 4.8) / 4.2) * plot.h;
      return pointToSegmentDist(pos.x, pos.y, x1, y1, x2, y2);
    }

    return Infinity;
  }

  _applyDrag(pos) {
    const st = this.lastState;
    if (!st) return;

    if (this.dragMode === 'swallow_lambda') {
      const lpW = Math.max(115, this.width * 0.52 - this.padding.left - 10);
      const ratio = clamp((pos.x - this.padding.left) / lpW, 0, 1);
      this.callbacks.onScrubLambda?.(+(ratio * 24).toFixed(2));
      return;
    }

    if (this.dragMode === 'line') {
      const plot = this.getPlotRect();
      if (st.mode === 'line_split') {
        const xVal = ((pos.x - plot.x) / plot.w) * 3.0;
        const yVal = ((plot.y + plot.h - pos.y) / plot.h) * 4.0;
        const meanX = 1.076923;
        const meanY = 1.80;
        const dx = xVal - meanX;
        if (Math.abs(dx) > 0.16) {
          const newM = clamp((yVal - meanY) / dx, -0.20, 1.60);
          const newB = meanY - newM * meanX;
          this.callbacks.onDragCandidateLine?.(newB, newM);
        }
      } else if (st.mode === 'fan_4pt') {
        const xVal = Math.max(0.45, ((pos.x - plot.x) / plot.w) * 4.8);
        const yVal = ((plot.y + plot.h - pos.y) / plot.h) * 4.2;
        const b0 = FOUR_POINT_KINK_DATA.b0;
        const rawM = clamp((yVal - b0) / xVal, -0.30, 0.90);
        const snappedM = Math.abs(rawM) < 0.012 ? 0 : +rawM.toFixed(3);
        this.callbacks.onDragCandidateLine?.(b0, snappedM);
      }
    }
  }

  _setupInteraction() {
    const getPos = (e) => {
      const r = this.canvas.getBoundingClientRect();
      if (r.width >= 10 && (Math.abs(r.width - this.width) > 1 || Math.abs(r.height - this.height) > 1)) {
        this.resize();
      }
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      const st = this.lastState;
      if (!st) return;
      const pos = getPos(e);

      if (st.mode === 'multi_swallow') {
        // Check right-half clickable parameter cards FIRST!
        for (const card of this.swallowCards) {
          if (pos.x >= card.x && pos.x <= card.x + card.w && pos.y >= card.y && pos.y <= card.y + card.h) {
            this.callbacks.onClickSwallowCard?.(card.key);
            return;
          }
        }
        // Only scrub λ if clicking inside the left-half Shrinkage Plot!
        const lpW = Math.max(115, this.width * 0.52 - this.padding.left - 10);
        if (pos.x >= this.padding.left - 10 && pos.x <= this.padding.left + lpW + 12) {
          this.dragMode = 'swallow_lambda';
          try {
            this.canvas.setPointerCapture(e.pointerId);
          } catch (_) {}
          this._applyDrag(pos);
        }
        return;
      }

      if (st.mode === 'line_split' || st.mode === 'fan_4pt') {
        // Check if clicking near the active line (<= 28px) -> smooth line tilt!
        if (this._distToActiveLinePx(pos) <= 28) {
          this.dragMode = 'line';
          try {
            this.canvas.setPointerCapture(e.pointerId);
          } catch (_) {}
          this._applyDrag(pos);
        }
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const st = this.lastState;
      if (!st) return;
      const pos = getPos(e);

      if (this.dragMode) {
        this._applyDrag(pos);
        this.canvas.style.cursor = this.dragMode === 'swallow_lambda' ? 'ew-resize' : 'grabbing';
        return;
      }

      if (st.mode === 'multi_swallow') {
        let hitC = null;
        for (const card of this.swallowCards) {
          if (pos.x >= card.x && pos.x <= card.x + card.w && pos.y >= card.y && pos.y <= card.y + card.h) {
            hitC = card;
            break;
          }
        }
        this.hoveredCard = hitC;
        const lpW = Math.max(115, this.width * 0.52 - this.padding.left - 10);
        if (hitC) {
          this.canvas.style.cursor = 'pointer';
        } else if (pos.x >= this.padding.left - 8 && pos.x <= this.padding.left + lpW + 8) {
          this.canvas.style.cursor = 'ew-resize';
        } else {
          this.canvas.style.cursor = 'default';
        }
        return;
      }

      let hit = null;
      let bestD = 14;
      for (const hp of this.hitPoints || []) {
        const d = Math.hypot(pos.x - hp.sx, pos.y - hp.sy);
        if (d < bestD) {
          bestD = d;
          hit = hp;
        }
      }
      this.hoveredPt = hit;

      if (hit) {
        this.canvas.style.cursor = 'pointer';
      } else if ((st.mode === 'line_split' || st.mode === 'fan_4pt') && this._distToActiveLinePx(pos) <= 26) {
        this.canvas.style.cursor = 'grab';
      } else {
        this.canvas.style.cursor = 'default';
      }
    });

    const stop = () => {
      this.dragMode = null;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
    this.canvas.addEventListener('pointerleave', () => {
      if (!this.dragMode) {
        this.hoveredPt = null;
        this.hoveredCard = null;
      }
    });
  }

  render(state) {
    this.lastState = state;
    this.hitPoints = [];
    this.swallowCards = [];
    const mode = state.mode || 'line_split';
    if (mode === 'squiggle') {
      this._renderSquiggle(state);
    } else if (mode === 'multi_swallow') {
      this._renderMultiSwallow(state);
    } else if (mode === 'fan_4pt') {
      this._renderFan4Pt(state);
    } else {
      this._renderLineSplit(state);
    }
  }

  _renderSquiggle(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      lambda = 0,
      regType = 'ridge',
      wiggleScale = null,
      showTestPoints = true,
      showResiduals = true
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const toX = (x) => plot.x + (x / 8.4) * plot.w;
    const toY = (y) => plot.y + plot.h - (y / 4.2) * plot.h;

    const rName = regType === 'lasso' ? 'Lasso L1' : regType === 'elastic' ? 'Elastic Net' : 'Ridge L2';
    this._drawAxes(ctx, plot, pal, {
      xLabel: 'Shoe Size (Hover Red Training vs. Blue New Data Points)',
      yLabel: 'Height',
      header:
        lambda < 0.15 && (wiggleScale === null || wiggleScale > 0.9)
          ? 'Overfitting Squiggle (λ = 0): Low Bias on Red Train, HIGH Variance on Blue New Data!'
          : `${rName} Squiggle (λ = ${lambda.toFixed(1)}): +Little Bias → Huge Drop in Variance!`
    });

    // Ghost wild squiggle (λ = 0) when regularized
    if (lambda > 0.08 || (wiggleScale !== null && wiggleScale < 0.92)) {
      ctx.strokeStyle = pal.isLight ? 'rgba(148, 163, 184, 0.45)' : 'rgba(148, 163, 184, 0.28)';
      ctx.lineWidth = 1.7;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i <= 90; i++) {
        const xv = 0.6 + (i / 90) * 7.4;
        const yv = evalSquiggleAtX(xv, 0, 'ridge', null);
        if (i === 0) ctx.moveTo(toX(xv), toY(yv));
        else ctx.lineTo(toX(xv), toY(yv));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Active green squiggle
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    for (let i = 0; i <= 96; i++) {
      const xv = 0.6 + (i / 96) * 7.4;
      const yv = evalSquiggleAtX(xv, lambda, regType, wiggleScale);
      if (i === 0) ctx.moveTo(toX(xv), toY(yv));
      else ctx.lineTo(toX(xv), toY(yv));
    }
    ctx.stroke();

    // Red Training Points (5)
    for (const p of SQUIGGLE_DATA.train) {
      const sx = toX(p.x);
      const sy = toY(p.y);
      const yHat = evalSquiggleAtX(p.x, lambda, regType, wiggleScale);
      const py = toY(yHat);
      if (showResiduals) {
        ctx.strokeStyle = 'rgba(244, 63, 94, 0.55)';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx, py);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = '#f43f5e';
      ctx.strokeStyle = pal.isLight ? '#881337' : '#ffe4e6';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      this.hitPoints.push({ sx, sy, label: `Training (${p.x}, ${p.y}) | ŷ=${yHat.toFixed(2)} | Err=${(p.y - yHat).toFixed(2)}` });
    }

    // Blue New Data (Test) Points (2)
    if (showTestPoints) {
      for (const p of SQUIGGLE_DATA.test) {
        const sx = toX(p.x);
        const sy = toY(p.y);
        const yHat = evalSquiggleAtX(p.x, lambda, regType, wiggleScale);
        const py = toY(yHat);
        if (showResiduals) {
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2.4;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx, py);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.fillStyle = '#3b82f6';
        ctx.strokeStyle = pal.isLight ? '#1e3a8a' : '#dbeafe';
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(sx, sy, 6.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        this.hitPoints.push({ sx, sy, label: `New Test Data (${p.x}, ${p.y}) | ŷ=${yHat.toFixed(2)} | Err=${(p.y - yHat).toFixed(2)}` });
      }
    }

    this._drawMiniLegend(ctx, plot, pal, [
      { color: '#f43f5e', text: '● Training (Red)' },
      { color: '#3b82f6', text: '● New Data (Blue)' }
    ]);

    this._drawHoverTooltip(ctx, pal);
    ctx.restore();
  }

  _renderLineSplit(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      candidateB = 0.4,
      candidateM = 1.3,
      optimalLine = { b: 1.2, m: 0.6 },
      lambda = 1,
      regType = 'ridge',
      showTestPoints = true,
      showResiduals = true
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const toX = (x) => plot.x + (x / 3.0) * plot.w;
    const toY = (y) => plot.y + plot.h - (y / 4.0) * plot.h;

    const regName = regType === 'lasso' ? 'Lasso' : regType === 'elastic' ? 'Elastic Net' : 'Ridge';
    this._drawAxes(ctx, plot, pal, {
      xLabel: 'Weight (Grab Near Line to Tilt Slope!)',
      yLabel: 'Height',
      header: `Height = ${candidateB.toFixed(2)} + ${candidateM.toFixed(2)} × Weight  ·  ${regName} (λ = ${lambda.toFixed(1)})`
    });

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y, plot.w, plot.h);
    ctx.clip();

    // 1. Horizontal Mean Height = 1.80 asymptotic reference (Page 169 Step 19!)
    ctx.strokeStyle = pal.isLight ? 'rgba(217, 119, 6, 0.40)' : 'rgba(251, 191, 36, 0.32)';
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(1.80));
    ctx.lineTo(toX(3.0), toY(1.80));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = pal.isLight ? '#b45309' : '#fcd34d';
    ctx.font = '600 9.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText('Mean Height = 1.80 (λ → ∞)', plot.x + plot.w - 6, toY(1.80) - 5);

    // 2. Steep Black OLS Reference Line (0.4 + 1.3 * Weight, SSR = 0 on Train!)
    ctx.strokeStyle = pal.isLight ? 'rgba(15, 23, 42, 0.42)' : 'rgba(226, 232, 240, 0.36)';
    ctx.lineWidth = 2.0;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(0.4));
    ctx.lineTo(toX(3.0), toY(0.4 + 1.3 * 3.0));
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Optimal Regularized Ghost Line if user dragged away from optimal
    if (Math.abs(candidateM - optimalLine.m) > 0.03) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(toX(0), toY(optimalLine.b));
      ctx.lineTo(toX(3.0), toY(optimalLine.b + optimalLine.m * 3.0));
      ctx.stroke();
    }

    // 4. Active Candidate Line!
    const isAtOLS = Math.abs(candidateM - 1.3) < 0.03 && Math.abs(candidateB - 0.4) < 0.05;
    ctx.strokeStyle = isAtOLS ? (pal.isLight ? '#0f172a' : '#f8fafc') : '#10b981';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(candidateB));
    ctx.lineTo(toX(3.0), toY(candidateB + candidateM * 3.0));
    ctx.stroke();

    // 5. Residuals + 2 Red Training Points & 3 Blue Testing Points
    for (const p of FIVE_PERSON_SPLIT.train) {
      const sx = toX(p.x);
      const sy = toY(p.y);
      const py = toY(candidateB + candidateM * p.x);
      if (showResiduals) {
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx, py);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = '#f43f5e';
      ctx.strokeStyle = pal.isLight ? '#881337' : '#ffe4e6';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sx, sy, 6.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      this.hitPoints.push({
        sx,
        sy,
        label: `Train (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) | ŷ=${(candidateB + candidateM * p.x).toFixed(2)}`
      });
    }

    if (showTestPoints) {
      for (const p of FIVE_PERSON_SPLIT.test) {
        const sx = toX(p.x);
        const sy = toY(p.y);
        const py = toY(candidateB + candidateM * p.x);
        if (showResiduals) {
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2.0;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx, py);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.fillStyle = '#3b82f6';
        ctx.strokeStyle = pal.isLight ? '#1e3a8a' : '#dbeafe';
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.arc(sx, sy, 6.4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        this.hitPoints.push({
          sx,
          sy,
          label: `Test (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) | ŷ=${(candidateB + candidateM * p.x).toFixed(2)}`
        });
      }
    }

    ctx.restore();

    this._drawMiniLegend(ctx, plot, pal, [
      { color: '#f43f5e', text: '● 2 Train' },
      { color: '#3b82f6', text: '● 3 Test' },
      { color: '#10b981', text: '━ Regularized' }
    ]);

    this._drawHoverTooltip(ctx, pal);
    ctx.restore();
  }

  _renderMultiSwallow(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const { lambda = 6, regType = 'ridge', elasticAlpha = 0.5, customMultiSlopes = null } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const multi = computeMultiFeatureParams(lambda, regType, elasticAlpha, customMultiSlopes);

    // Left 52%: Coefficient Shrinkage Paths vs. λ (0..24)
    const lp = {
      x: this.padding.left,
      y: 28,
      w: Math.max(115, this.width * 0.52 - this.padding.left - 10),
      h: this.height - 64
    };
    const toLX = (lam) => lp.x + (clamp(lam, 0, 24) / 24) * lp.w;
    const toLY = (val) => lp.y + lp.h - (clamp(val, 0, 0.9) / 0.9) * lp.h;

    this._drawAxes(ctx, lp, pal, {
      xLabel: 'Penalty λ (Drag Here to Scrub λ)',
      yLabel: 'Slope Size',
      header:
        regType === 'lasso'
          ? 'Lasso (L1): Useless Swallow Hits EXACT 0!'
          : regType === 'elastic'
          ? 'Elastic Net (L1+L2): Eliminates Swallow!'
          : 'Ridge (L2): Swallow Shrinks, NEVER Hits 0!'
    });

    const colors = { w: '#3b82f6', s: '#06b6d4', a: '#f43f5e' };
    for (const fIdx of [0, 1, 2]) {
      const fKey = ['w', 's', 'a'][fIdx];
      ctx.strokeStyle = colors[fKey];
      ctx.lineWidth = fKey === 'a' ? 3.0 : 2.3;
      ctx.beginPath();
      for (let i = 0; i <= 60; i++) {
        const lam = (i / 60) * 24;
        const m = computeMultiFeatureParams(lam, regType, elasticAlpha).features[fIdx].slope;
        if (i === 0) ctx.moveTo(toLX(lam), toLY(m));
        else ctx.lineTo(toLX(lam), toLY(m));
      }
      ctx.stroke();
    }

    // Current λ vertical scrubber bar
    const curX = toLX(lambda);
    ctx.strokeStyle = pal.isLight ? '#0f172a' : '#facc15';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(curX, lp.y);
    ctx.lineTo(curX, lp.y + lp.h);
    ctx.stroke();
    ctx.setLineDash([]);

    // Active slope dots at current λ (or current GD step)
    multi.features.forEach((f) => {
      ctx.fillStyle = colors[f.key];
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(curX, toLY(f.slope), 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });

    // Right 46%: Clickable Parameter Gauge Cards (Collision-Free Concise Labels!)
    const rx = lp.x + lp.w + 16;
    const rw = Math.max(130, this.width - rx - 12);
    const rows = [
      {
        key: 'intercept',
        title: 'intercept',
        val: multi.intercept,
        max: 2.0,
        color: '#a855f7',
        badge: 'No Penalty!'
      },
      {
        key: 'w',
        title: 'slope_w (Weight)',
        val: multi.features[0].slope,
        max: 0.9,
        color: '#3b82f6',
        badge: multi.features[0].isZero ? '0.000' : multi.features[0].slope.toFixed(3)
      },
      {
        key: 's',
        title: 'slope_s (Shoe)',
        val: multi.features[1].slope,
        max: 0.9,
        color: '#06b6d4',
        badge: multi.features[1].isZero ? '0.000' : multi.features[1].slope.toFixed(3)
      },
      {
        key: 'a',
        title: 'slope_a (Swallow)',
        val: multi.features[2].slope,
        max: 0.9,
        color: '#f43f5e',
        badge: multi.features[2].isZero ? '✗ 0.000!' : `${multi.features[2].slope.toFixed(3)} ≠ 0`
      }
    ];

    const cardH = (lp.h - 18) / 4;
    rows.forEach((r, idx) => {
      const ry = lp.y + idx * (cardH + 6);
      this.swallowCards.push({ key: r.key, x: rx, y: ry, w: rw, h: cardH });
      const isHover = this.hoveredCard?.key === r.key;

      ctx.fillStyle = pal.nodeCardBg;
      roundRect(ctx, rx, ry, rw, cardH, 7);
      ctx.fill();
      ctx.strokeStyle = isHover
        ? '#38bdf8'
        : idx === 3 && multi.features[2].isZero
        ? '#10b981'
        : pal.gridStroke;
      ctx.lineWidth = isHover || (idx === 3 && multi.features[2].isZero) ? 1.8 : 1;
      ctx.stroke();

      ctx.font = '600 9.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.axisTitle;
      ctx.textAlign = 'left';
      ctx.fillText(r.title, rx + 8, ry + 13);

      ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
      ctx.fillStyle = idx === 3 && multi.features[2].isZero ? '#10b981' : r.color;
      ctx.textAlign = 'right';
      ctx.fillText(r.badge, rx + rw - 8, ry + 13);

      const bx = rx + 8;
      const bw = rw - 16;
      const by = ry + cardH - 12;
      ctx.fillStyle = pal.isLight ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.14)';
      roundRect(ctx, bx, by, bw, 6, 3);
      ctx.fill();

      const fillW = Math.max(r.val > 1e-6 ? 3 : 0, (r.val / r.max) * bw);
      if (fillW > 0) {
        ctx.fillStyle = r.color;
        roundRect(ctx, bx, by, fillW, 6, 3);
        ctx.fill();
      }
    });

    ctx.restore();
  }

  _renderFan4Pt(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      candidateM = 0.44,
      lambda = 10,
      regType = 'ridge',
      elasticAlpha = 0.5,
      showLambdaFamily = true,
      showLambda400 = false,
      customPoints = null
    } = state;

    const pts = customPoints || FOUR_POINT_KINK_DATA.points;
    const b0 = FOUR_POINT_KINK_DATA.b0;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const toX = (x) => plot.x + (x / 4.8) * plot.w;
    const toY = (y) => plot.y + plot.h - (y / 4.2) * plot.h;

    this._drawAxes(ctx, plot, pal, {
      xLabel: 'Weight (Grab Near Line to Tilt Slope m!)',
      yLabel: 'Height',
      header:
        Math.abs(candidateM) < 1e-4
          ? `4-Point Slope Sweep · Optimal Slope m = 0.000 (Horizontal Line! BAM!)`
          : `4-Point Slope Sweep · Active Slope m = ${candidateM.toFixed(3)} (λ = ${lambda.toFixed(0)})`
    });

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y, plot.w, plot.h);
    ctx.clip();

    if (showLambdaFamily) {
      const fams = showLambda400
        ? [...KINK_LAMBDA_FAMILIES, { lambda: 400, color: '#dc2626', label: 'λ = 400' }]
        : KINK_LAMBDA_FAMILIES;
      for (const fam of fams) {
        const fm = solveKinkOptimalSlope(fam.lambda, regType, elasticAlpha, pts);
        ctx.strokeStyle = fam.color;
        ctx.globalAlpha = Math.abs(fam.lambda - lambda) < 0.5 ? 0.9 : 0.28;
        ctx.lineWidth = Math.abs(fam.lambda - lambda) < 0.5 ? 2.4 : 1.6;
        ctx.beginPath();
        ctx.moveTo(toX(0), toY(b0));
        ctx.lineTo(toX(4.8), toY(b0 + fm * 4.8));
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = Math.abs(candidateM) < 1e-4 ? '#a855f7' : '#38bdf8';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(b0));
    ctx.lineTo(toX(4.8), toY(b0 + candidateM * 4.8));
    ctx.stroke();

    for (const p of pts) {
      const sx = toX(p.x);
      const sy = toY(p.y);
      const py = toY(b0 + candidateM * p.x);

      ctx.strokeStyle = 'rgba(16, 185, 129, 0.65)';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx, py);
      ctx.stroke();

      ctx.fillStyle = '#22c55e';
      ctx.strokeStyle = pal.isLight ? '#14532d' : '#dcfce7';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      this.hitPoints.push({
        sx,
        sy,
        label: `Point (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) | Residual=${(p.y - (b0 + candidateM * p.x)).toFixed(2)}`
      });
    }

    ctx.restore();
    this._drawHoverTooltip(ctx, pal);
    ctx.restore();
  }

  _drawAxes(ctx, plot, pal, labels) {
    ctx.strokeStyle = pal.gridStroke;
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const gx = plot.x + (i / 4) * plot.w;
      const gy = plot.y + (i / 4) * plot.h;
      ctx.beginPath();
      ctx.moveTo(gx, plot.y);
      ctx.lineTo(gx, plot.y + plot.h);
      ctx.moveTo(plot.x, gy);
      ctx.lineTo(plot.x + plot.w, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(plot.x, plot.y);
    ctx.lineTo(plot.x, plot.y + plot.h);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
    ctx.stroke();

    ctx.fillStyle = pal.axisTitle;
    fitText(ctx, labels.header, plot.x, 15, this.width - plot.x - 10, 10.5, true);

    ctx.font = '500 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(labels.xLabel, plot.x + plot.w * 0.5, this.height - 9);

    ctx.save();
    ctx.translate(15, plot.y + plot.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(labels.yLabel, 0, 0);
    ctx.restore();
  }

  _drawMiniLegend(ctx, plot, pal, items) {
    const colW = 104;
    const w = items.length * colW + 10;
    const x = plot.x + 8;
    const y = plot.y + 6;
    ctx.fillStyle = pal.tooltipBg;
    roundRect(ctx, x, y, Math.min(w, plot.w - 16), 20, 5);
    ctx.fill();
    ctx.font = '600 9.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    items.forEach((it, idx) => {
      ctx.fillStyle = it.color;
      ctx.fillText(it.text, x + 7 + idx * colW, y + 13);
    });
  }

  _drawHoverTooltip(ctx, pal) {
    if (!this.hoveredPt) return;
    const hp = this.hoveredPt;
    ctx.font = '600 10px "SF Mono", Menlo, monospace';
    const bw = ctx.measureText(hp.label).width + 14;
    const bx = clamp(hp.sx - bw * 0.5, 8, this.width - bw - 8);
    const by = hp.sy > 42 ? hp.sy - 26 : hp.sy + 12;
    ctx.fillStyle = pal.tooltipBg;
    roundRect(ctx, bx, by, bw, 20, 5);
    ctx.fill();
    ctx.strokeStyle = pal.tooltipBorder;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = pal.tooltipPrimary;
    ctx.textAlign = 'left';
    ctx.fillText(hp.label, bx + 7, by + 13);
  }
}

/**
 * Bottom-Left Score Decomposition & Equation Breakdown Canvas
 */
export class RegBreakdownCanvasRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 620;
    this.height = 220;
    this.actionBoxes = [];
    this.hoveredBox = null;

    this._setupInteraction();
    this.resize();
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = r.width;
    this.height = r.height;
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
  }

  _setupInteraction() {
    const getPos = (e) => {
      const r = this.canvas.getBoundingClientRect();
      if (r.width >= 10 && (Math.abs(r.width - this.width) > 1 || Math.abs(r.height - this.height) > 1)) {
        this.resize();
      }
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    this.canvas.addEventListener('pointermove', (e) => {
      const pos = getPos(e);
      let hit = null;
      for (const b of this.actionBoxes) {
        if (pos.x >= b.x && pos.x <= b.x + b.w && pos.y >= b.y && pos.y <= b.y + b.h) {
          hit = b;
          break;
        }
      }
      this.hoveredBox = hit;
      this.canvas.style.cursor = hit ? 'pointer' : 'default';
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.hoveredBox = null;
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      const pos = getPos(e);
      for (const b of this.actionBoxes) {
        if (pos.x >= b.x && pos.x <= b.x + b.w && pos.y >= b.y && pos.y <= b.y + b.h) {
          this.callbacks.onAction?.(b.action);
          break;
        }
      }
    });
  }

  render(state) {
    this.lastState = state;
    this.actionBoxes = [];
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const w = this.width;
    const h = this.height;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, w, h);

    if (state.mode === 'squiggle') {
      this._renderSquiggleBiasVariance(ctx, w, h, pal, state);
    } else if (state.mode === 'multi_swallow') {
      this._renderSwallowEquation(ctx, w, h, pal, state);
    } else {
      this._renderScoreComparisonBars(ctx, w, h, pal, state);
    }

    ctx.restore();
  }

  _renderSquiggleBiasVariance(ctx, w, h, pal, state) {
    const { squiggleStats = { trainSSR: 0, testSSR: 3.5 }, lambda = 0, regType = 'ridge' } = state;
    const rTag = regType === 'lasso' ? 'Lasso L1' : regType === 'elastic' ? 'Elastic Net' : 'Ridge L2';

    ctx.fillStyle = pal.axisTitle;
    fitText(
      ctx,
      `${rTag} Bias–Variance Trade-off (λ = ${lambda.toFixed(2)}) · Click Either Bar to Test!`,
      16,
      19,
      w - 32,
      11,
      true
    );

    const rows = [
      {
        action: 'squiggle_overfit',
        label: 'Training Error (Bias) — Click for λ = 0 Overfit',
        val: squiggleStats.trainSSR,
        max: 4.0,
        color: '#f43f5e',
        desc: lambda < 0.2 ? 'Tiny! Fits Training Data tightly (Low Bias)' : 'Slightly higher (+Little Bias)'
      },
      {
        action: 'squiggle_sweet',
        label: 'New Data Error (Variance) — Click for λ = 2.5 Regularized',
        val: squiggleStats.testSSR,
        max: 4.0,
        color: '#3b82f6',
        desc: lambda < 0.2 ? 'TERRIBLE! Huge error on New Data (High Variance!)' : 'MUCH LOWER! Great predictions on New Data! ★'
      }
    ];

    rows.forEach((r, idx) => {
      const y = 32 + idx * 72;
      const box = { x: 16, y, w: w - 32, h: 63, action: r.action };
      this.actionBoxes.push(box);
      const isHi = this.hoveredBox?.action === r.action;

      ctx.fillStyle = pal.nodeCardBg;
      roundRect(ctx, box.x, box.y, box.w, box.h, 9);
      ctx.fill();
      ctx.strokeStyle = isHi ? '#38bdf8' : pal.gridStroke;
      ctx.lineWidth = isHi ? 1.8 : 1;
      ctx.stroke();

      ctx.font = '700 10.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.axisTitle;
      ctx.textAlign = 'left';
      ctx.fillText(r.label, box.x + 12, box.y + 17);

      ctx.font = '700 11px "SF Mono", Menlo, monospace';
      ctx.fillStyle = r.color;
      ctx.textAlign = 'right';
      ctx.fillText(`SSR = ${r.val.toFixed(2)}`, box.x + box.w - 12, box.y + 17);

      const barW = box.w - 24;
      ctx.fillStyle = pal.isLight ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.14)';
      roundRect(ctx, box.x + 12, box.y + 26, barW, 12, 5);
      ctx.fill();

      const fillW = Math.max(4, Math.min(1, r.val / r.max) * barW);
      ctx.fillStyle = r.color;
      roundRect(ctx, box.x + 12, box.y + 26, fillW, 12, 5);
      ctx.fill();

      ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.tickText;
      ctx.textAlign = 'left';
      ctx.fillText(r.desc, box.x + 12, box.y + 52);
    });

    ctx.fillStyle = '#10b981';
    fitText(
      ctx,
      'BAM! Regularization trades a small increase in Bias for a BIG decrease in Variance!',
      16,
      h - 10,
      w - 32,
      10,
      true
    );
  }

  _renderSwallowEquation(ctx, w, h, pal, state) {
    const { lambda = 6, regType = 'ridge', elasticAlpha = 0.5, customMultiSlopes = null } = state;
    const multi = computeMultiFeatureParams(lambda, regType, elasticAlpha, customMultiSlopes);
    const fw = multi.features[0];
    const fs = multi.features[1];
    const fa = multi.features[2];

    const eqBox = { x: 16, y: 12, w: w - 32, h: 98 };
    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, eqBox.x, eqBox.y, eqBox.w, eqBox.h, 10);
    ctx.fill();
    ctx.strokeStyle = fa.isZero ? '#10b981' : pal.axisStroke;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = pal.mutedText;
    const hdr =
      regType === 'lasso'
        ? `LASSO (λ=${lambda.toFixed(1)}) · Penalty = λ(|slope_w| + |slope_s| + |slope_a|)`
        : regType === 'elastic'
        ? `ELASTIC NET (λ=${lambda.toFixed(1)}) · Combines L1 |slope| + L2 slope²`
        : `RIDGE (λ=${lambda.toFixed(1)}) · Penalty = λ(slope_w² + slope_s² + slope_a²) [No Intercept!]`;
    fitText(ctx, hdr, eqBox.x + 12, eqBox.y + 18, eqBox.w - 24, 10, true);

    const prefix = `Height = ${multi.intercept.toFixed(2)} + ${fw.slope.toFixed(2)}·Wt + ${fs.slope.toFixed(2)}·Shoe `;
    const swallowTerm = `+ ${fa.slope.toFixed(3)}·Swallow`;
    let fontSize = 11.5;
    ctx.font = `700 ${fontSize}px "SF Mono", Menlo, monospace`;
    if (ctx.measureText(prefix + swallowTerm).width > eqBox.w - 24) {
      fontSize = 10;
      ctx.font = `700 ${fontSize}px "SF Mono", Menlo, monospace`;
    }

    ctx.fillStyle = pal.axisTitle;
    ctx.textAlign = 'left';
    ctx.fillText(prefix, eqBox.x + 12, eqBox.y + 47);
    const pw = ctx.measureText(prefix).width;

    ctx.fillStyle = fa.isZero ? '#94a3b8' : '#f43f5e';
    ctx.fillText(swallowTerm, eqBox.x + 12 + pw, eqBox.y + 47);
    const swW = ctx.measureText(swallowTerm).width;

    // RED X CROSS-OUT OVER SWALLOW WHEN ZEROED BY LASSO / ELASTIC NET (Page 174 Step 6!)
    if (fa.isZero) {
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(eqBox.x + 10 + pw, eqBox.y + 36);
      ctx.lineTo(eqBox.x + 14 + pw + swW, eqBox.y + 52);
      ctx.moveTo(eqBox.x + 10 + pw, eqBox.y + 52);
      ctx.lineTo(eqBox.x + 14 + pw + swW, eqBox.y + 36);
      ctx.stroke();

      ctx.fillStyle = '#10b981';
      fitText(
        ctx,
        `→ Clean Model: Height = ${multi.intercept.toFixed(2)} + ${fw.slope.toFixed(2)}·Wt + ${fs.slope.toFixed(2)}·Shoe  (Swallow Excluded! BAM!)`,
        eqBox.x + 12,
        eqBox.y + 77,
        eqBox.w - 24,
        10.5,
        true
      );
    } else {
      ctx.fillStyle = '#f59e0b';
      fitText(
        ctx,
        `→ slope_a = ${fa.slope.toFixed(3)} ≠ 0: Useless Swallow Airspeed remains in the model!`,
        eqBox.x + 12,
        eqBox.y + 77,
        eqBox.w - 24,
        10.5,
        true
      );
    }

    const btns = [
      { action: 'set_ridge', label: 'Ridge (L2: Never 0)', active: regType === 'ridge', color: '#3b82f6' },
      { action: 'set_lasso', label: 'Lasso (L1: Zeroes!)', active: regType === 'lasso', color: '#10b981' },
      { action: 'set_elastic', label: 'Elastic Net (Both!)', active: regType === 'elastic', color: '#a855f7' }
    ];
    const gap = 10;
    const bw = (w - 32 - gap * 2) / 3;
    btns.forEach((b, i) => {
      const bx = 16 + i * (bw + gap);
      const by = 122;
      const bh = 38;
      this.actionBoxes.push({ x: bx, y: by, w: bw, h: bh, action: b.action });
      ctx.fillStyle = b.active
        ? pal.isLight ? 'rgba(16, 185, 129, 0.14)' : 'rgba(56, 189, 248, 0.18)'
        : pal.nodeCardBg;
      roundRect(ctx, bx, by, bw, bh, 8);
      ctx.fill();
      ctx.strokeStyle = b.active ? b.color : pal.gridStroke;
      ctx.lineWidth = b.active ? 2.0 : 1.1;
      ctx.stroke();

      ctx.fillStyle = b.active ? pal.axisTitle : pal.tickText;
      ctx.font = '700 10.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(b.label, bx + bw * 0.5, by + 23);
    });

    ctx.fillStyle = pal.tickText;
    ctx.font = '600 10px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(
      `Total Score = SSR (${multi.ssr.toFixed(2)}) + Penalty (${multi.penalty.toFixed(2)}) = ${multi.total.toFixed(2)}`,
      w * 0.5,
      h - 11
    );
  }

  _renderScoreComparisonBars(ctx, w, h, pal, state) {
    const {
      mode = 'line_split',
      candidateB = 1.2,
      candidateM = 0.6,
      lambda = 1,
      regType = 'ridge',
      elasticAlpha = 0.5,
      olsRef = { b: 0.4, m: 1.3 },
      trainPts = FIVE_PERSON_SPLIT.train,
      testSSR_OLS = 1.96,
      testSSR_Cand = 0.14
    } = state;

    const olsScore = computeRegularizedScore(trainPts, olsRef.b, olsRef.m, lambda, regType, elasticAlpha);
    const candScore = computeRegularizedScore(trainPts, candidateB, candidateM, lambda, regType, elasticAlpha);

    const penFormula =
      regType === 'lasso'
        ? `${lambda.toFixed(1)}×|${candidateM.toFixed(2)}|`
        : regType === 'elastic'
        ? `${lambda.toFixed(1)}×(L1+L2)`
        : `${lambda.toFixed(1)}×(${candidateM.toFixed(2)})²`;

    const scoreTitle = regType === 'lasso' ? 'Lasso Score' : regType === 'elastic' ? 'Elastic Score' : 'Ridge Score';

    ctx.fillStyle = pal.axisTitle;
    fitText(
      ctx,
      `${scoreTitle} = SSR (${candScore.ssr.toFixed(2)}) + Penalty (${penFormula} = ${candScore.penalty.toFixed(2)}) = ${candScore.total.toFixed(2)}`,
      16,
      19,
      w - 32,
      10.5,
      true
    );

    const maxScore = Math.max(2.0, olsScore.total, candScore.total) * 1.08;
    const rows = [
      {
        action: 'snap_ols',
        title: `Unregularized OLS Line (m = ${olsRef.m.toFixed(2)})`,
        ssr: olsScore.ssr,
        pen: olsScore.penalty,
        tot: olsScore.total,
        winner: olsScore.total < candScore.total - 1e-4
      },
      {
        action: 'snap_optimal',
        title: `Active / Regularized Line (m = ${candidateM.toFixed(3)})`,
        ssr: candScore.ssr,
        pen: candScore.penalty,
        tot: candScore.total,
        winner: candScore.total <= olsScore.total + 1e-4
      }
    ];

    rows.forEach((r, idx) => {
      const y = 30 + idx * 70;
      const box = { x: 16, y, w: w - 32, h: 61, action: r.action };
      this.actionBoxes.push(box);
      const isHi = this.hoveredBox?.action === r.action;

      ctx.fillStyle = pal.nodeCardBg;
      roundRect(ctx, box.x, box.y, box.w, box.h, 9);
      ctx.fill();
      ctx.strokeStyle = isHi ? '#38bdf8' : r.winner ? 'rgba(16, 185, 129, 0.55)' : pal.gridStroke;
      ctx.lineWidth = isHi || r.winner ? 1.7 : 1;
      ctx.stroke();

      ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.axisTitle;
      ctx.textAlign = 'left';
      ctx.fillText(`${r.title}  (Click)`, box.x + 10, box.y + 16);

      ctx.font = '700 10.5px "SF Mono", Menlo, monospace';
      ctx.fillStyle = r.winner ? '#10b981' : pal.tickText;
      ctx.textAlign = 'right';
      ctx.fillText(
        `${r.ssr.toFixed(2)} + ${r.pen.toFixed(2)} = ${r.tot.toFixed(2)}${r.winner ? ' ★' : ''}`,
        box.x + box.w - 10,
        box.y + 16
      );

      const barX = box.x + 10;
      const barY = box.y + 25;
      const barW = box.w - 20;
      ctx.fillStyle = pal.isLight ? 'rgba(15,23,42,0.07)' : 'rgba(148,163,184,0.13)';
      roundRect(ctx, barX, barY, barW, 13, 4);
      ctx.fill();

      const ssrW = (r.ssr / maxScore) * barW;
      const penW = (r.pen / maxScore) * barW;
      if (ssrW > 0.5) {
        ctx.fillStyle = '#3b82f6';
        roundRect(ctx, barX, barY, Math.max(3, ssrW), 13, 4);
        ctx.fill();
      }
      if (penW > 0.5) {
        ctx.fillStyle = '#f59e0b';
        roundRect(ctx, barX + ssrW, barY, Math.max(3, penW), 13, 4);
        ctx.fill();
      }

      ctx.font = '500 9.5px "SF Mono", Menlo, monospace';
      ctx.fillStyle = pal.mutedText;
      ctx.textAlign = 'left';
      ctx.fillText(
        `■ Blue: Train SSR (${r.ssr.toFixed(2)})   ■ Gold: ${regType.toUpperCase()} Penalty (${r.pen.toFixed(2)})`,
        barX,
        box.y + 52
      );
    });

    ctx.font = '600 10px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    if (mode === 'line_split') {
      ctx.fillStyle = testSSR_Cand <= testSSR_OLS ? '#38bdf8' : pal.tickText;
      ctx.fillText(
        `Held-Out Blue Test SSR:  OLS = ${testSSR_OLS.toFixed(2)}  vs.  Active Line = ${testSSR_Cand.toFixed(2)}`,
        w * 0.5,
        h - 10
      );
    } else {
      ctx.fillStyle = pal.tickText;
      ctx.fillText(
        Math.abs(candidateM) < 1e-4
          ? 'At Slope = 0, Penalty = 0! Lasso locks onto 0 at the sharp V-kink!'
          : 'Click either bar above or scrub the Objective Curve on the right!',
        w * 0.5,
        h - 10
      );
    }
  }
}

function fitText(ctx, text, x, y, maxW, baseSize = 10.5, mono = true) {
  const fam = mono
    ? '"SF Mono", Menlo, monospace'
    : '-apple-system, BlinkMacSystemFont, "Inter", sans-serif';
  let sz = baseSize;
  ctx.font = `600 ${sz}px ${fam}`;
  while (sz > 8.5 && ctx.measureText(text).width > maxW) {
    sz -= 0.5;
    ctx.font = `600 ${sz}px ${fam}`;
  }
  ctx.textAlign = 'left';
  ctx.fillText(text, x, y);
}

function pointToSegmentDist(px, py, x1, y1, x2, y2) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = clamp(((px - x1) * vx + (py - y1) * vy) / lenSq, 0, 1);
  return Math.hypot(px - (x1 + t * vx), py - (y1 + t * vy));
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
