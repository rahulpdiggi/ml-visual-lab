// Right-Column & Bottom-Dock Interactive Canvas Renderers for Tab 4: Regularization
// 1. RegObjectiveCanvasRenderer:
//    - 'objective_slope': Plots SSR + Penalty vs. Slope Values (λ = 0, 10, 20, 40, 400 Parabolas & Lasso V-Kink at 0!)
//    - 'objective_dual': Overlays Ridge Parabola, Lasso V-Kink, & Elastic Net at the SAME λ side-by-side!
//    - 'cv_lambda': Cross-Validation Train SSR vs. Held-Out Test SSR across λ!
// 2. RegShrinkageSparkRenderer:
//    - Mode-aware Shrinkage / CV Sparkline matching the active chapter's dataset & λ slider domain!

import {
  KINK_LAMBDA_FAMILIES,
  evalKinkObjectiveAtSlope,
  solveKinkOptimalSlope,
  FIVE_PERSON_SPLIT,
  solveOptimalRegularizedLine,
  computeLineSSR,
  computeSquiggleMetrics,
  computeMultiFeatureParams
} from './reg_math.js';
import { getCanvasPalette } from './theme.js';

export class RegObjectiveCanvasRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 480;
    this.height = 265;
    this.padding = { top: 28, right: 24, bottom: 42, left: 54 };

    this.isScrubbing = false;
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

  getPlotRect() {
    return {
      x: this.padding.left,
      y: this.padding.top,
      w: Math.max(40, this.width - this.padding.left - this.padding.right),
      h: Math.max(40, this.height - this.padding.top - this.padding.bottom)
    };
  }

  _setupInteraction() {
    const getPos = (e) => {
      const r = this.canvas.getBoundingClientRect();
      if (r.width >= 10 && (Math.abs(r.width - this.width) > 1 || Math.abs(r.height - this.height) > 1)) {
        this.resize();
      }
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    const scrubAt = (pos) => {
      const st = this.lastState;
      if (!st) return;
      const plot = this.getPlotRect();
      const ratio = clamp((pos.x - plot.x) / plot.w, 0, 1);

      if (st.rightMode === 'cv_lambda') {
        const maxLam = st.leftMode === 'multi_swallow' ? 24 : 8.0;
        this.callbacks.onScrubLambda?.(+(ratio * maxLam).toFixed(2));
      } else {
        const minM = st.leftMode === 'line_split' ? -0.2 : -0.32;
        const maxM = st.leftMode === 'line_split' ? 1.55 : 0.92;
        const mVal = minM + ratio * (maxM - minM);
        const snappedM = Math.abs(mVal) < 0.014 ? 0 : +mVal.toFixed(3);
        this.callbacks.onScrubSlope?.(snappedM);
      }
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      const pos = getPos(e);
      this.isScrubbing = true;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch (_) {}
      scrubAt(pos);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const pos = getPos(e);
      if (this.isScrubbing) {
        scrubAt(pos);
        this.canvas.style.cursor = 'grabbing';
      } else {
        this.canvas.style.cursor = 'ew-resize';
      }
    });

    const stop = () => {
      this.isScrubbing = false;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
  }

  render(state) {
    this.lastState = state;
    if (state.rightMode === 'cv_lambda') {
      this._renderCVLambda(state);
    } else if (state.rightMode === 'objective_dual') {
      this._renderDualParabolaVsKink(state);
    } else {
      this._renderObjectiveVsSlope(state);
    }
  }

  _renderObjectiveVsSlope(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      leftMode = 'fan_4pt',
      regType = 'ridge',
      elasticAlpha = 0.5,
      lambda = 10,
      candidateM = 0.34,
      showLambdaFamily = true,
      showLambda400 = false,
      revealedSlopeDots = null
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const isSplit2Pt = leftMode === 'line_split';
    const minM = isSplit2Pt ? -0.2 : -0.32;
    const maxM = isSplit2Pt ? 1.55 : 0.92;
    const maxY = isSplit2Pt ? 3.0 : 22.0;

    const toX = (m) => plot.x + ((m - minM) / (maxM - minM)) * plot.w;
    const toY = (v) => plot.y + plot.h - (v / maxY) * plot.h;

    const evalObj = (m, lam, rType = regType) => {
      if (isSplit2Pt) {
        const meanX = 1.076923;
        const meanY = 1.80;
        const b = meanY - m * meanX;
        const ssr = computeLineSSR(FIVE_PERSON_SPLIT.train, b, m);
        const pen =
          rType === 'lasso'
            ? lam * Math.abs(m)
            : rType === 'elastic'
            ? lam * (elasticAlpha * Math.abs(m) + (1 - elasticAlpha) * m * m)
            : lam * m * m;
        return ssr + pen;
      }
      return evalKinkObjectiveAtSlope(m, lam, rType, elasticAlpha).total;
    };

    const yTitle =
      regType === 'lasso'
        ? 'SSR + λ × |slope|'
        : regType === 'elastic'
        ? 'SSR + Elastic Penalty'
        : 'SSR + λ × slope²';

    const optM = isSplit2Pt
      ? solveOptimalRegularizedLine(FIVE_PERSON_SPLIT.train, lambda, regType, elasticAlpha).m
      : solveKinkOptimalSlope(lambda, regType, elasticAlpha);

    this._drawAxes(ctx, plot, pal, {
      minX: minM,
      maxX: maxM,
      maxY,
      xTicks: isSplit2Pt ? [0, 0.6, 1.3] : [0, 0.4, 0.8],
      yTicks: isSplit2Pt ? [0, 1.0, 2.0, 3.0] : [0, 5, 10, 15, 20],
      xLabel: 'Slope Values (Click or Drag to Scrub Slope!)',
      yLabel: yTitle,
      header: `${yTitle}  ·  Min m* = ${optM.toFixed(3)}${Math.abs(optM) < 1e-6 ? ' (EXACT 0!)' : ''}`
    });

    const zeroX = toX(0);
    ctx.strokeStyle = pal.isLight ? 'rgba(15, 23, 42, 0.25)' : 'rgba(148, 163, 184, 0.28)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(zeroX, plot.y);
    ctx.lineTo(zeroX, plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y, plot.w, plot.h);
    ctx.clip();

    if (!isSplit2Pt && showLambdaFamily) {
      const fams = showLambda400
        ? [...KINK_LAMBDA_FAMILIES, { lambda: 400, color: '#dc2626', label: 'λ=400' }]
        : KINK_LAMBDA_FAMILIES;

      for (const fam of fams) {
        const isCurrent = Math.abs(fam.lambda - lambda) < 0.5;
        ctx.strokeStyle = fam.color;
        ctx.globalAlpha = isCurrent ? 0.96 : 0.36;
        ctx.lineWidth = isCurrent ? 3.0 : 1.9;
        const samples = [];
        for (let i = 0; i <= 110; i++) samples.push(minM + (i / 110) * (maxM - minM));
        samples.push(0);
        samples.sort((a, b) => a - b);

        ctx.beginPath();
        samples.forEach((mv, idx) => {
          const sx = toX(mv);
          const sy = toY(evalObj(mv, fam.lambda));
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    const matchesFam =
      !isSplit2Pt &&
      showLambdaFamily &&
      [0, 10, 20, 40, ...(showLambda400 ? [400] : [])].some((lv) => Math.abs(lv - lambda) < 0.5);

    if (!matchesFam) {
      ctx.strokeStyle = regType === 'lasso' ? '#10b981' : regType === 'elastic' ? '#a855f7' : '#38bdf8';
      ctx.lineWidth = 3.0;
      const samples = [];
      for (let i = 0; i <= 110; i++) samples.push(minM + (i / 110) * (maxM - minM));
      samples.push(0);
      samples.sort((a, b) => a - b);
      ctx.beginPath();
      samples.forEach((mv, idx) => {
        const sx = toX(mv);
        const sy = toY(evalObj(mv, lambda));
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }

    if (!isSplit2Pt && revealedSlopeDots !== null) {
      const discreteSlopes = [0.0, 0.2, 0.4, 0.6, 0.8].slice(0, revealedSlopeDots);
      for (const sm of discreteSlopes) {
        const sx = toX(sm);
        const sy = toY(evalObj(sm, lambda));
        ctx.fillStyle = '#3b82f6';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    if ((regType === 'lasso' || regType === 'elastic') && lambda > 0.2) {
      const ky = toY(evalObj(0, lambda));
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(zeroX - 16, ky - 18, 32, 34);
      ctx.setLineDash([]);

      ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
      ctx.fillStyle = pal.isLight ? '#b91c1c' : '#fca5a5';
      ctx.textAlign = 'left';
      ctx.fillText(
        Math.abs(optM) < 1e-6 ? '← Sharp Kink IS Min (m*=0!)' : '← V-Kink at m=0',
        zeroX + 20,
        ky - 6
      );
    }

    const optX = toX(optM);
    const optY = toY(evalObj(optM, lambda));
    ctx.fillStyle = '#10b981';
    ctx.strokeStyle = '#052e16';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(optX, optY, 5.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const curX = toX(candidateM);
    const curVal = evalObj(candidateM, lambda);
    const curY = toY(curVal);
    ctx.fillStyle = '#facc15';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.arc(curX, curY, 6.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.restore();

    if (!isSplit2Pt && showLambdaFamily) {
      const fams = showLambda400
        ? [...KINK_LAMBDA_FAMILIES, { lambda: 400, color: '#dc2626', label: 'λ=400' }]
        : KINK_LAMBDA_FAMILIES;
      ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
      ctx.textAlign = 'right';
      fams.forEach((f, idx) => {
        ctx.fillStyle = f.color;
        ctx.fillText(`● λ=${f.lambda}`, plot.x + plot.w - 6, plot.y + 14 + idx * 13);
      });
    }

    ctx.restore();
  }

  _renderDualParabolaVsKink(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const { lambda = 35, candidateM = 0.0, regType = 'lasso', elasticAlpha = 0.5 } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const minM = -0.32;
    const maxM = 0.92;
    const maxY = 22.0;
    const toX = (m) => plot.x + ((m - minM) / (maxM - minM)) * plot.w;
    const toY = (v) => plot.y + plot.h - (v / maxY) * plot.h;

    const mRidge = solveKinkOptimalSlope(lambda, 'ridge');
    const mLasso = solveKinkOptimalSlope(lambda, 'lasso');
    const mElastic = solveKinkOptimalSlope(lambda, 'elastic', elasticAlpha);

    this._drawAxes(ctx, plot, pal, {
      minX: minM,
      maxX: maxM,
      maxY,
      xTicks: [0, 0.4, 0.8],
      yTicks: [0, 5, 10, 15, 20],
      xLabel: 'Slope Values (Ridge Parabola vs. Lasso Sharp V-Kink)',
      yLabel: 'Total Objective Score',
      header: `λ=${lambda.toFixed(0)}: Ridge m*=${mRidge.toFixed(3)} (>0) vs Lasso m*=${mLasso.toFixed(3)}`
    });

    const zeroX = toX(0);
    ctx.strokeStyle = pal.isLight ? 'rgba(15,23,42,0.22)' : 'rgba(148,163,184,0.26)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(zeroX, plot.y);
    ctx.lineTo(zeroX, plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y, plot.w, plot.h);
    ctx.clip();

    const samples = [];
    for (let i = 0; i <= 110; i++) samples.push(minM + (i / 110) * (maxM - minM));
    samples.push(0);
    samples.sort((a, b) => a - b);

    // 1. Ridge Smooth Parabola (Blue)
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = regType === 'ridge' ? 3.2 : 2.2;
    ctx.beginPath();
    samples.forEach((mv, idx) => {
      const sx = toX(mv);
      const sy = toY(evalKinkObjectiveAtSlope(mv, lambda, 'ridge').total);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();

    // 2. Lasso V-Kink Curve (Emerald)
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = regType === 'lasso' ? 3.2 : 2.2;
    ctx.beginPath();
    samples.forEach((mv, idx) => {
      const sx = toX(mv);
      const sy = toY(evalKinkObjectiveAtSlope(mv, lambda, 'lasso').total);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();

    // 3. Elastic Net Curve (Purple) when Elastic Net is active
    if (regType === 'elastic') {
      ctx.strokeStyle = '#a855f7';
      ctx.lineWidth = 3.0;
      ctx.beginPath();
      samples.forEach((mv, idx) => {
        const sx = toX(mv);
        const sy = toY(evalKinkObjectiveAtSlope(mv, lambda, 'elastic', elasticAlpha).total);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }

    const rMinY = toY(evalKinkObjectiveAtSlope(mRidge, lambda, 'ridge').total);
    ctx.fillStyle = '#3b82f6';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(toX(mRidge), rMinY, 5.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const lMinY = toY(evalKinkObjectiveAtSlope(mLasso, lambda, 'lasso').total);
    ctx.fillStyle = '#10b981';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(toX(mLasso), lMinY, 5.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (regType === 'elastic') {
      const eMinY = toY(evalKinkObjectiveAtSlope(mElastic, lambda, 'elastic', elasticAlpha).total);
      ctx.fillStyle = '#a855f7';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(toX(mElastic), eMinY, 5.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Active candidate cursor & yellow orb on active penalty curve!
    const activeCurY = toY(evalKinkObjectiveAtSlope(candidateM, lambda, regType, elasticAlpha).total);
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.5)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(toX(candidateM), plot.y);
    ctx.lineTo(toX(candidateM), plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#facc15';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.arc(toX(candidateM), activeCurY, 5.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.restore();

    ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#3b82f6';
    ctx.fillText(`● Ridge m*=${mRidge.toFixed(3)}`, plot.x + plot.w - 8, plot.y + 15);
    ctx.fillStyle = '#10b981';
    ctx.fillText(`● Lasso m*=${mLasso.toFixed(3)}`, plot.x + plot.w - 8, plot.y + 29);
    if (regType === 'elastic') {
      ctx.fillStyle = '#a855f7';
      ctx.fillText(`● Elastic m*=${mElastic.toFixed(3)}`, plot.x + plot.w - 8, plot.y + 43);
    }

    ctx.restore();
  }

  _renderCVLambda(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const { leftMode = 'line_split', regType = 'ridge', elasticAlpha = 0.5, lambda = 1 } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const maxLam = leftMode === 'multi_swallow' ? 24 : 8.0;
    const maxY = leftMode === 'squiggle' ? 4.2 : 2.2;

    const toX = (lam) => plot.x + (clamp(lam, 0, maxLam) / maxLam) * plot.w;
    const toY = (v) => plot.y + plot.h - (clamp(v, 0, maxY) / maxY) * plot.h;

    this._drawAxes(ctx, plot, pal, {
      minX: 0,
      maxX: maxLam,
      maxY,
      xTicks: leftMode === 'multi_swallow' ? [0, 6, 12, 18, 24] : [0, 1, 2, 4, 6, 8],
      yTicks: leftMode === 'squiggle' ? [0, 1, 2, 3, 4] : [0, 0.5, 1.0, 1.5, 2.0],
      xLabel: 'Regularization Strength λ (Click or Drag to Tune via CV!)',
      yLabel: 'Sum of Squared Residuals (SSR)',
      header: 'Cross-Validation: Train Error (Bias) vs. Test Error (Variance)'
    });

    const evalPair = (lam) => {
      if (leftMode === 'squiggle') {
        return computeSquiggleMetrics(lam, regType);
      }
      if (leftMode === 'multi_swallow') {
        const m = computeMultiFeatureParams(lam, regType, elasticAlpha);
        const swallowNoise = m.features[2].slope;
        const usefulLoss = m.features[0].ssrCost + m.features[1].ssrCost;
        const trainSSR = 0.35 + 0.05 * Math.min(25, usefulLoss * 4 + (0.35 - swallowNoise));
        // Held-out validation penalizes keeping the useless Swallow noise slope!
        const testSSR = 0.38 + 6.5 * swallowNoise * swallowNoise + 0.12 * usefulLoss;
        return { trainSSR, testSSR };
      }
      const opt = solveOptimalRegularizedLine(FIVE_PERSON_SPLIT.train, lam, regType, elasticAlpha);
      return {
        trainSSR: computeLineSSR(FIVE_PERSON_SPLIT.train, opt.b, opt.m),
        testSSR: computeLineSSR(FIVE_PERSON_SPLIT.test, opt.b, opt.m)
      };
    };

    let bestLam = 0;
    let bestTest = Infinity;

    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const lam = (i / 80) * maxLam;
      const { trainSSR } = evalPair(lam);
      if (i === 0) ctx.moveTo(toX(lam), toY(trainSSR));
      else ctx.lineTo(toX(lam), toY(trainSSR));
    }
    ctx.stroke();

    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const lam = (i / 80) * maxLam;
      const { testSSR } = evalPair(lam);
      if (testSSR < bestTest) {
        bestTest = testSSR;
        bestLam = lam;
      }
      if (i === 0) ctx.moveTo(toX(lam), toY(testSSR));
      else ctx.lineTo(toX(lam), toY(testSSR));
    }
    ctx.stroke();

    ctx.fillStyle = '#10b981';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(toX(bestLam), toY(bestTest), 5.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
    ctx.fillStyle = '#10b981';
    const bestX = toX(bestLam);
    const alignRight = bestX > plot.x + plot.w * 0.58;
    ctx.textAlign = alignRight ? 'right' : 'left';
    ctx.fillText(
      `★ Best CV λ ≈ ${bestLam.toFixed(1)}`,
      bestX + (alignRight ? -8 : 8),
      Math.min(plot.y + plot.h - 6, toY(bestTest) + 13)
    );

    const curX = toX(lambda);
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(curX, plot.y);
    ctx.lineTo(curX, plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#3b82f6';
    ctx.fillText('● Testing SSR (Variance)', plot.x + plot.w - 8, plot.y + 15);
    ctx.fillStyle = '#f43f5e';
    ctx.fillText('● Training SSR (Bias)', plot.x + plot.w - 8, plot.y + 29);

    ctx.restore();
  }

  _drawAxes(ctx, plot, pal, cfg) {
    const toX = (x) => plot.x + ((x - cfg.minX) / (cfg.maxX - cfg.minX)) * plot.w;
    const toY = (y) => plot.y + plot.h - (y / cfg.maxY) * plot.h;

    ctx.strokeStyle = pal.gridStroke;
    ctx.lineWidth = 1;
    for (const xt of cfg.xTicks) {
      const sx = toX(xt);
      ctx.beginPath();
      ctx.moveTo(sx, plot.y);
      ctx.lineTo(sx, plot.y + plot.h);
      ctx.stroke();
    }
    for (const yt of cfg.yTicks) {
      const sy = toY(yt);
      ctx.beginPath();
      ctx.moveTo(plot.x, sy);
      ctx.lineTo(plot.x + plot.w, sy);
      ctx.stroke();
    }

    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(plot.x, plot.y);
    ctx.lineTo(plot.x, plot.y + plot.h);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
    ctx.stroke();

    ctx.fillStyle = pal.tickText;
    ctx.font = '500 10px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    for (const xt of cfg.xTicks) {
      ctx.fillText(String(xt), toX(xt), plot.y + plot.h + 14);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yt of cfg.yTicks) {
      ctx.fillText(String(yt), plot.x - 7, toY(yt));
    }

    ctx.fillStyle = pal.axisTitle;
    let sz = 10.5;
    ctx.font = `600 ${sz}px "SF Mono", Menlo, monospace`;
    while (sz > 8.5 && ctx.measureText(cfg.header).width > this.width - plot.x - 10) {
      sz -= 0.5;
      ctx.font = `600 ${sz}px "SF Mono", Menlo, monospace`;
    }
    ctx.textAlign = 'left';
    ctx.fillText(cfg.header, plot.x, 15);

    ctx.font = '500 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(cfg.xLabel, plot.x + plot.w * 0.5, this.height - 8);

    ctx.save();
    ctx.translate(15, plot.y + plot.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(cfg.yLabel, 0, 0);
    ctx.restore();
  }
}

/**
 * Mode-Aware Bottom-Right Dock Sparkline: Always Matches Current Dataset & λ Slider Range!
 */
export class RegShrinkageSparkRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 240;
    this.height = 68;
    this._setupInteraction();
    this.resize();
  }

  _setupInteraction() {
    const scrub = (e) => {
      const r = this.canvas.getBoundingClientRect();
      const w = r.width > 10 ? r.width : this.width;
      const ratio = clamp((e.clientX - r.left - 10) / Math.max(1, w - 20), 0, 1);
      const maxL = this.lastMaxLambda || 10;
      this.callbacks.onScrubLambda?.(+(ratio * maxL).toFixed(2));
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      this.isDown = true;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch (_) {}
      scrub(e);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      this.canvas.style.cursor = 'pointer';
      if (this.isDown) scrub(e);
    });
    const stop = () => {
      this.isDown = false;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
  }

  resize() {
    const r = this.canvas.parentElement?.getBoundingClientRect();
    if (!r || r.width < 10 || r.height < 10) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = r.width;
    this.height = r.height;
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
  }

  render(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const { leftMode = 'fan_4pt', regType = 'ridge', lambda = 1, maxLambda = 10 } = state;
    this.lastMaxLambda = maxLambda;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    const pad = { l: 10, r: 10, t: 11, b: 12 };
    const pw = Math.max(20, this.width - pad.l - pad.r);
    const ph = Math.max(20, this.height - pad.t - pad.b);
    const toX = (lam) => pad.l + (clamp(lam, 0, maxLambda) / maxLambda) * pw;

    // Zero baseline
    ctx.strokeStyle = pal.isLight ? 'rgba(15,23,42,0.22)' : 'rgba(148,163,184,0.28)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t + ph);
    ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    if (leftMode === 'squiggle') {
      const toY = (v) => pad.t + ph - (clamp(v, 0, 4.0) / 4.0) * ph;
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const lv = (i / 40) * maxLambda;
        const st = computeSquiggleMetrics(lv, regType);
        if (i === 0) ctx.moveTo(toX(lv), toY(st.testSSR));
        else ctx.lineTo(toX(lv), toY(st.testSSR));
      }
      ctx.stroke();

      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const lv = (i / 40) * maxLambda;
        const st = computeSquiggleMetrics(lv, regType);
        if (i === 0) ctx.moveTo(toX(lv), toY(st.trainSSR));
        else ctx.lineTo(toX(lv), toY(st.trainSSR));
      }
      ctx.stroke();

      ctx.font = '600 9px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#3b82f6';
      ctx.textAlign = 'left';
      ctx.fillText('Blue: Test SSR', pad.l + 2, pad.t + 7);
      ctx.fillStyle = '#f43f5e';
      ctx.textAlign = 'right';
      ctx.fillText('Red: Train', pad.l + pw - 2, pad.t + 7);
    } else if (leftMode === 'multi_swallow') {
      // Plot Swallow slope under Ridge (Blue >0) vs Lasso (Green =0 at λ≥0.9!)
      const toY = (v) => pad.t + ph - (clamp(v, 0, 0.38) / 0.38) * ph;
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let i = 0; i <= 45; i++) {
        const lv = (i / 45) * maxLambda;
        const sr = computeMultiFeatureParams(lv, 'ridge').features[2].slope;
        if (i === 0) ctx.moveTo(toX(lv), toY(sr));
        else ctx.lineTo(toX(lv), toY(sr));
      }
      ctx.stroke();

      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      for (let i = 0; i <= 45; i++) {
        const lv = (i / 45) * maxLambda;
        const sl = computeMultiFeatureParams(lv, 'lasso').features[2].slope;
        if (i === 0) ctx.moveTo(toX(lv), toY(sl));
        else ctx.lineTo(toX(lv), toY(sl));
      }
      ctx.stroke();

      ctx.font = '600 9px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#3b82f6';
      ctx.textAlign = 'left';
      ctx.fillText('Swallow L2>0', pad.l + 2, pad.t + 7);
      ctx.fillStyle = '#10b981';
      ctx.textAlign = 'right';
      ctx.fillText('L1→0 (λ≥0.9)', pad.l + pw - 2, pad.t + 7);
    } else if (leftMode === 'line_split') {
      const toY = (v) => pad.t + ph - (clamp(v, 0, 1.35) / 1.35) * ph;
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let i = 0; i <= 45; i++) {
        const lv = (i / 45) * maxLambda;
        const mr = solveOptimalRegularizedLine(FIVE_PERSON_SPLIT.train, lv, 'ridge').m;
        if (i === 0) ctx.moveTo(toX(lv), toY(mr));
        else ctx.lineTo(toX(lv), toY(mr));
      }
      ctx.stroke();

      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      for (let i = 0; i <= 45; i++) {
        const lv = (i / 45) * maxLambda;
        const ml = solveOptimalRegularizedLine(FIVE_PERSON_SPLIT.train, lv, 'lasso').m;
        if (i === 0) ctx.moveTo(toX(lv), toY(ml));
        else ctx.lineTo(toX(lv), toY(ml));
      }
      ctx.stroke();

      ctx.font = '600 9px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#3b82f6';
      ctx.textAlign = 'left';
      ctx.fillText('L2>0', pad.l + 2, pad.t + 7);
      ctx.fillStyle = '#10b981';
      ctx.textAlign = 'right';
      ctx.fillText('L1→0 (λ≥2.1)', pad.l + pw - 2, pad.t + 7);
    } else {
      const toY = (m) => pad.t + ph - (clamp(m, 0, 0.48) / 0.48) * ph;
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i <= 50; i++) {
        const lam = (i / 50) * maxLambda;
        const mr = solveKinkOptimalSlope(lam, 'ridge');
        if (i === 0) ctx.moveTo(toX(lam), toY(mr));
        else ctx.lineTo(toX(lam), toY(mr));
      }
      ctx.stroke();

      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i <= 50; i++) {
        const lam = (i / 50) * maxLambda;
        const ml = solveKinkOptimalSlope(lam, 'lasso');
        if (i === 0) ctx.moveTo(toX(lam), toY(ml));
        else ctx.lineTo(toX(lam), toY(ml));
      }
      ctx.stroke();

      ctx.font = '600 9px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#3b82f6';
      ctx.textAlign = 'left';
      ctx.fillText('L2>0', pad.l + 2, pad.t + 7);
      ctx.fillStyle = '#10b981';
      ctx.textAlign = 'right';
      ctx.fillText('L1→0 (λ≥32)', pad.l + pw - 2, pad.t + 7);
    }

    const cx = toX(lambda);
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, pad.t - 2);
    ctx.lineTo(cx, pad.t + ph + 2);
    ctx.stroke();

    ctx.restore();
  }
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
