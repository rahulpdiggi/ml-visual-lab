// Right-Column & Bottom-Dock Canvas Renderers for Model Evaluation:
// 1. EvalROCCanvasRenderer: Interactive ROC Curve, AUC Overlay + Clickable Rectangles/Triangles Geometry, & Precision-Recall Graph!
// 2. EvalMetricBarsRenderer: Clickable 60fps Animated Bar Gauges for TPR/Sens/Recall, Specificity, Precision, and FPR!

import { NAIVE_BAYES_ROC_POINTS, NAIVE_BAYES_AUC_SHAPES } from './eval_math.js';
import { getCanvasPalette } from './theme.js';

export class EvalROCCanvasRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 480;
    this.height = 260;
    this.padding = { top: 28, right: 26, bottom: 44, left: 56 };

    this.dotHitPoints = [];
    this.presetHitPoints = [];
    this.shapeHitBoxes = [];
    this.legendActionBox = null;

    this.hoveredDot = null;
    this.hoveredPreset = null;
    this.hoveredShape = null;
    this.isScrubbingCurve = false;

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

  toX(val) {
    const p = this.getPlotRect();
    return p.x + val * p.w;
  }

  toY(val) {
    const p = this.getPlotRect();
    return p.y + p.h - val * p.h;
  }

  _findNearestCurvePoint(pos, maxDist = 28) {
    let best = null;
    let bestD = maxDist;
    for (const pt of this.dotHitPoints) {
      const d = Math.hypot(pos.x - pt.sx, pos.y - pt.sy);
      if (d < bestD) {
        bestD = d;
        best = pt;
      }
    }
    return best;
  }

  _hitShape(pos) {
    for (let i = this.shapeHitBoxes.length - 1; i >= 0; i--) {
      const sh = this.shapeHitBoxes[i];
      if (sh.type === 'rect') {
        if (pos.x >= sh.sx0 && pos.x <= sh.sx1 && pos.y >= sh.sy1 && pos.y <= sh.sy0) {
          return sh;
        }
      } else {
        // Right triangle with vertices (sx0, sy0), (sx1, sy0), (sx1, sy1)
        if (pos.x >= sh.sx0 - 4 && pos.x <= sh.sx1 + 4 && pos.y >= sh.sy1 - 4 && pos.y <= sh.sy0 + 4) {
          return sh;
        }
      }
    }
    return null;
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
      const pos = getPos(e);

      // 1. Check legend action box in AUC Compare mode
      if (this.legendActionBox) {
        const b = this.legendActionBox;
        if (pos.x >= b.x && pos.x <= b.x + b.w && pos.y >= b.y && pos.y <= b.y + b.h) {
          this.callbacks.onToggleAUCShapes?.(true);
          return;
        }
      }

      // 2. Check AUC Geometric Shapes
      const sh = this._hitShape(pos);
      if (sh) {
        this.callbacks.onSelectAUCShape?.(sh);
        return;
      }

      // 3. Check Heart Disease Preset Model markers (Chapters 1-4)
      for (const pm of this.presetHitPoints) {
        if (Math.hypot(pos.x - pm.sx, pos.y - pm.sy) < 18) {
          this.callbacks.onSelectPresetModel?.(pm.id);
          return;
        }
      }

      // 4. Check Curve Points (ROC, PR, or AUC Compare) + start smooth curve scrubbing!
      const nearest = this._findNearestCurvePoint(pos, 34);
      if (nearest) {
        this.isScrubbingCurve = true;
        try {
          this.canvas.setPointerCapture(e.pointerId);
        } catch (_) {}
        this.hoveredDot = nearest;
        this.callbacks.onSelectThreshold?.(nearest.threshold);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const pos = getPos(e);

      if (this.isScrubbingCurve && this.dotHitPoints.length > 0) {
        const nearest = this._findNearestCurvePoint(pos, 220);
        if (nearest) {
          this.hoveredDot = nearest;
          this.callbacks.onSelectThreshold?.(nearest.threshold);
        }
        this.canvas.style.cursor = 'grabbing';
        return;
      }

      this.hoveredShape = this._hitShape(pos);
      if (this.hoveredShape) {
        this.hoveredDot = null;
        this.hoveredPreset = null;
        this.canvas.style.cursor = 'pointer';
        return;
      }

      if (this.legendActionBox) {
        const b = this.legendActionBox;
        if (pos.x >= b.x && pos.x <= b.x + b.w && pos.y >= b.y && pos.y <= b.y + b.h) {
          this.canvas.style.cursor = 'pointer';
          this.hoveredDot = null;
          return;
        }
      }

      let hitPreset = null;
      for (const pm of this.presetHitPoints) {
        if (Math.hypot(pos.x - pm.sx, pos.y - pm.sy) < 18) {
          hitPreset = pm;
          break;
        }
      }
      this.hoveredPreset = hitPreset;
      if (hitPreset) {
        this.hoveredDot = null;
        this.canvas.style.cursor = 'pointer';
        return;
      }

      const best = this._findNearestCurvePoint(pos, 26);
      this.hoveredDot = best;
      this.canvas.style.cursor = best ? 'pointer' : 'default';
    });

    const stop = () => {
      this.isScrubbingCurve = false;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
    this.canvas.addEventListener('pointerleave', () => {
      if (!this.isScrubbingCurve) {
        this.hoveredDot = null;
        this.hoveredPreset = null;
        this.hoveredShape = null;
      }
    });
  }

  render(state) {
    this.lastState = state;
    this.dotHitPoints = [];
    this.presetHitPoints = [];
    this.shapeHitBoxes = [];
    this.legendActionBox = null;
    const viewMode = state.viewMode || 'roc';

    if (viewMode === 'pr') {
      this._renderPrecisionRecall(state);
    } else if (viewMode === 'auc_compare') {
      this._renderAUCComparison(state);
    } else {
      this._renderROC(state);
    }
  }

  _renderROC(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      curvePoints = [],
      auc = 0.90,
      revealedCount = null,
      currentMetrics = null,
      showSweetSpots = false,
      isPresetMatrix = false,
      presetPair = null,
      activeCVModel = 'nb'
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    this._drawUnitAxes(ctx, plot, pal, {
      xLabel: 'False Positive Rate (1 − Specificity)',
      yLabel: 'True Positive Rate (Recall)',
      header: isPresetMatrix
        ? `ROC Operating Space · Active FPR=${((currentMetrics?.fpr ?? 0) * 100).toFixed(0)}%, TPR=${((currentMetrics?.tpr ?? 0) * 100).toFixed(0)}%`
        : `ROC Curve · AUC = ${auc.toFixed(3)}`
    });

    // Random-Guess Diagonal Line (TPR = FPR, green dashed)
    ctx.strokeStyle = pal.isLight ? 'rgba(5, 150, 105, 0.55)' : 'rgba(52, 211, 153, 0.55)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(this.toX(0), this.toY(0));
    ctx.lineTo(this.toX(1), this.toY(1));
    ctx.stroke();
    ctx.setLineDash([]);

    if (isPresetMatrix && presetPair) {
      // Draw subtle Heart Disease reference curve + clickable NB & LR model points!
      ctx.strokeStyle = pal.isLight ? 'rgba(99, 102, 241, 0.35)' : 'rgba(129, 140, 248, 0.32)';
      ctx.lineWidth = 2.0;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(this.toX(0), this.toY(0));
      ctx.quadraticCurveTo(this.toX(0.06), this.toY(0.95), this.toX(1), this.toY(1));
      ctx.stroke();
      ctx.setLineDash([]);

      for (const m of [
        { id: 'nb', label: 'NB', stats: presetPair.nb, color: '#3b82f6' },
        { id: 'lr', label: 'LR', stats: presetPair.lr, color: '#f43f5e' }
      ]) {
        const sx = this.toX(m.stats.fpr);
        const sy = this.toY(m.stats.tpr);
        this.presetHitPoints.push({ id: m.id, sx, sy, label: m.label, stats: m.stats });
        ctx.fillStyle = m.color;
        ctx.strokeStyle = pal.isLight ? '#0f172a' : '#f8fafc';
        ctx.lineWidth = activeCVModel === m.id ? 2.2 : 1.3;
        ctx.beginPath();
        ctx.arc(sx, sy, 5.4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
        ctx.fillStyle = m.color;
        ctx.textAlign = m.id === 'nb' ? 'left' : 'right';
        ctx.fillText(m.label, sx + (m.id === 'nb' ? 8 : -8), sy + (m.id === 'nb' ? 4 : -6));
      }
    } else {
      const limit = revealedCount !== null ? Math.min(curvePoints.length, revealedCount) : curvePoints.length;
      const visiblePts = curvePoints.slice(0, limit);

      // Faint ghost dots for unrevealed steps in Chapter 6 so user sees where the curve is heading
      if (revealedCount !== null && revealedCount < curvePoints.length) {
        for (let i = revealedCount; i < curvePoints.length; i++) {
          const gp = curvePoints[i];
          ctx.fillStyle = pal.isLight ? 'rgba(148, 163, 184, 0.32)' : 'rgba(148, 163, 184, 0.22)';
          ctx.beginPath();
          ctx.arc(this.toX(gp.fpr), this.toY(gp.tpr), 3.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (visiblePts.length >= 2 && (revealedCount === null || revealedCount >= curvePoints.length)) {
        ctx.fillStyle = pal.isLight ? 'rgba(244, 63, 94, 0.12)' : 'rgba(244, 63, 94, 0.15)';
        ctx.beginPath();
        ctx.moveTo(this.toX(visiblePts[0].fpr), this.toY(0));
        for (const pt of visiblePts) {
          ctx.lineTo(this.toX(pt.fpr), this.toY(pt.tpr));
        }
        ctx.lineTo(this.toX(visiblePts[visiblePts.length - 1].fpr), this.toY(0));
        ctx.closePath();
        ctx.fill();
      }

      if (visiblePts.length >= 2) {
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        visiblePts.forEach((pt, idx) => {
          const sx = this.toX(pt.fpr);
          const sy = this.toY(pt.tpr);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }

      // Register ALL visible curve points for click & drag scrubbing (both 10-pt and 205-pt!)
      const drawDiscreteDots = visiblePts.length <= 25;
      for (const pt of visiblePts) {
        const sx = this.toX(pt.fpr);
        const sy = this.toY(pt.tpr);
        this.dotHitPoints.push({ sx, sy, mode: 'roc', ...pt });

        if (drawDiscreteDots) {
          ctx.fillStyle = pal.isLight ? '#94a3b8' : '#cbd5e1';
          ctx.strokeStyle = pal.isLight ? '#1e293b' : '#0f172a';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(sx, sy, 4.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      if (showSweetSpots && visiblePts.length >= 7 && visiblePts.length <= 25) {
        const spotA = { sx: this.toX(0), sy: this.toY(0.6), lbl: '0 FP (T=0.95)' };
        const spotB = { sx: this.toX(0.25), sy: this.toY(1.0), lbl: '100% TPR (T=0.195)' };
        ctx.font = '600 9.5px "SF Mono", Menlo, monospace';
        ctx.fillStyle = pal.isLight ? '#047857' : '#6ee7b7';
        ctx.textAlign = 'left';
        ctx.fillText(`← ${spotA.lbl}`, spotA.sx + 9, spotA.sy + 3);
        ctx.fillText(`↓ ${spotB.lbl}`, spotB.sx - 10, spotB.sy - 9);
      }
    }

    // Hover ring on curve
    if (this.hoveredDot) {
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(this.hoveredDot.sx, this.hoveredDot.sy, 7.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Current Operating Beacon on ROC!
    if (currentMetrics) {
      const cx = this.toX(currentMetrics.fpr);
      const cy = this.toY(currentMetrics.tpr);

      ctx.strokeStyle = 'rgba(250, 204, 21, 0.5)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, plot.y + plot.h);
      ctx.lineTo(cx, cy);
      ctx.lineTo(plot.x, cy);
      ctx.stroke();
      ctx.setLineDash([]);

      const glow = ctx.createRadialGradient(cx, cy, 1, cx, cy, 15);
      glow.addColorStop(0, '#fde047');
      glow.addColorStop(1, 'rgba(250, 204, 21, 0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(cx, cy, 15, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#facc15';
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 5.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    this._drawHoverDotTooltip(ctx, pal);
    ctx.restore();
  }

  _renderAUCComparison(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const { curvePoints = [], showAUCShapes = false, selectedShapeLabel = null } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    this._drawUnitAxes(ctx, plot, pal, {
      xLabel: 'False Positive Rate',
      yLabel: 'True Positive Rate',
      header: showAUCShapes
        ? 'Naive Bayes AUC = 0.500 + 0.200 + 0.100 + 0.025 + 0.025 = 0.850!'
        : 'AUC Comparison: Logistic Regression (0.90) vs. Naive Bayes (0.85)'
    });

    if (showAUCShapes) {
      for (const sh of NAIVE_BAYES_AUC_SHAPES) {
        const sx0 = this.toX(sh.x0);
        const sx1 = this.toX(sh.x1);
        const sy0 = this.toY(sh.y0);
        const sy1 = this.toY(sh.y1);
        this.shapeHitBoxes.push({ ...sh, sx0, sx1, sy0, sy1 });

        const isHi =
          (this.hoveredShape && this.hoveredShape.label === sh.label) ||
          (selectedShapeLabel && selectedShapeLabel === sh.label);

        ctx.fillStyle = isHi
          ? 'rgba(250, 204, 21, 0.38)'
          : sh.type === 'rect'
          ? 'rgba(59, 130, 246, 0.22)'
          : 'rgba(245, 158, 11, 0.30)';
        ctx.strokeStyle = isHi ? '#facc15' : '#be123c';
        ctx.lineWidth = isHi ? 2.6 : 2.0;

        ctx.beginPath();
        if (sh.type === 'rect') {
          ctx.rect(sx0, sy1, sx1 - sx0, sy0 - sy1);
        } else {
          ctx.moveTo(sx0, sy0);
          ctx.lineTo(sx1, sy0);
          ctx.lineTo(sx1, sy1);
          ctx.closePath();
        }
        ctx.fill();
        ctx.stroke();

        if (sh.area >= 0.10) {
          ctx.fillStyle = pal.axisTitle;
          ctx.font = '700 10.5px "SF Mono", Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.fillText(sh.area.toFixed(3), (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5 + 4);
        } else {
          ctx.fillStyle = pal.isLight ? '#b45309' : '#fde047';
          ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
          ctx.textAlign = 'left';
          ctx.fillText(`▲ ${sh.area.toFixed(3)}`, sx0 + 4, sy1 - 5);
        }
      }

      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      NAIVE_BAYES_ROC_POINTS.forEach((p, i) =>
        i === 0 ? ctx.moveTo(this.toX(p.fpr), this.toY(p.tpr)) : ctx.lineTo(this.toX(p.fpr), this.toY(p.tpr))
      );
      ctx.stroke();

      if (this.hoveredShape) {
        const sh = this.hoveredShape;
        const txt = `${sh.type === 'rect' ? 'Rectangle' : 'Triangle'}: ${sh.label}`;
        ctx.font = '600 10.5px "SF Mono", Menlo, monospace';
        const bw = ctx.measureText(txt).width + 14;
        const bx = Math.min(this.width - bw - 8, Math.max(8, (sh.sx0 + sh.sx1) * 0.5 - bw * 0.5));
        const by = Math.max(plot.y + 4, sh.sy1 - 24);
        ctx.fillStyle = pal.tooltipBg;
        roundRect(ctx, bx, by, bw, 20, 5);
        ctx.fill();
        ctx.strokeStyle = pal.tooltipBorder;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = pal.tooltipPrimary;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(txt, bx + 7, by + 10);
      }
    } else {
      ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
      ctx.beginPath();
      ctx.moveTo(this.toX(0), this.toY(0));
      curvePoints.forEach((p) => ctx.lineTo(this.toX(p.fpr), this.toY(p.tpr)));
      ctx.lineTo(this.toX(1), this.toY(0));
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = 'rgba(59, 130, 246, 0.18)';
      ctx.beginPath();
      ctx.moveTo(this.toX(0), this.toY(0));
      NAIVE_BAYES_ROC_POINTS.forEach((p) => ctx.lineTo(this.toX(p.fpr), this.toY(p.tpr)));
      ctx.lineTo(this.toX(1), this.toY(0));
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      NAIVE_BAYES_ROC_POINTS.forEach((p, i) =>
        i === 0 ? ctx.moveTo(this.toX(p.fpr), this.toY(p.tpr)) : ctx.lineTo(this.toX(p.fpr), this.toY(p.tpr))
      );
      ctx.stroke();

      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 3.0;
      ctx.beginPath();
      curvePoints.forEach((p, i) => {
        const sx = this.toX(p.fpr);
        const sy = this.toY(p.tpr);
        this.dotHitPoints.push({ sx, sy, mode: 'roc', ...p });
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Clickable Legend inside bottom-right of plot
      const lx = plot.x + plot.w - 190;
      const ly = plot.y + plot.h - 56;
      this.legendActionBox = { x: lx, y: ly, w: 182, h: 48 };
      ctx.fillStyle = pal.tooltipBg;
      roundRect(ctx, lx, ly, 182, 48, 6);
      ctx.fill();
      ctx.strokeStyle = pal.tooltipBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillStyle = '#f43f5e';
      ctx.fillText('● Logistic AUC = 0.90 ★', lx + 8, ly + 14);
      ctx.fillStyle = '#3b82f6';
      ctx.fillText('● Naive Bayes AUC = 0.85', lx + 8, ly + 28);
      ctx.fillStyle = pal.mutedText;
      ctx.font = '500 9px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText('Click to decompose 0.85 shapes →', lx + 8, ly + 41);
    }

    this._drawHoverDotTooltip(ctx, pal);
    ctx.restore();
  }

  _renderPrecisionRecall(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      curvePoints = [],
      currentMetrics = null,
      isPresetMatrix = false,
      presetPair = null,
      activeCVModel = 'nb'
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    this._drawUnitAxes(ctx, plot, pal, {
      xLabel: 'Precision = TP / (TP + FP)  [No TN!]',
      yLabel: 'Recall (Sensitivity / TPR)',
      header: 'Precision-Recall Graph (Click or Drag Curve to Test Cutoff!)'
    });

    if (isPresetMatrix && presetPair) {
      for (const m of [
        { id: 'nb', label: 'NB', stats: presetPair.nb, color: '#3b82f6' },
        { id: 'lr', label: 'LR', stats: presetPair.lr, color: '#f43f5e' }
      ]) {
        const sx = this.toX(m.stats.precision);
        const sy = this.toY(m.stats.recall);
        this.presetHitPoints.push({ id: m.id, sx, sy, label: m.label, stats: m.stats });
        ctx.fillStyle = m.color;
        ctx.strokeStyle = pal.isLight ? '#0f172a' : '#f8fafc';
        ctx.lineWidth = activeCVModel === m.id ? 2.2 : 1.3;
        ctx.beginPath();
        ctx.arc(sx, sy, 5.4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = '700 9.5px "SF Mono", Menlo, monospace';
        ctx.fillStyle = m.color;
        ctx.textAlign = 'left';
        ctx.fillText(m.label, sx + 8, sy + (m.id === 'nb' ? -4 : 8));
      }
    } else {
      if (curvePoints.length >= 2) {
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        curvePoints.forEach((pt, i) => {
          const sx = this.toX(pt.precision);
          const sy = this.toY(pt.recall);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }

      // Register ALL PR curve points (even 205-point imbalanced!) for click & drag scrubbing!
      const drawDots = curvePoints.length <= 25;
      for (const pt of curvePoints) {
        const sx = this.toX(pt.precision);
        const sy = this.toY(pt.recall);
        this.dotHitPoints.push({ sx, sy, mode: 'pr', ...pt });

        if (drawDots) {
          ctx.fillStyle = '#34d399';
          ctx.strokeStyle = '#064e3b';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    if (this.hoveredDot) {
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(this.hoveredDot.sx, this.hoveredDot.sy, 7.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (currentMetrics) {
      const cx = this.toX(currentMetrics.precision);
      const cy = this.toY(currentMetrics.recall);

      ctx.strokeStyle = 'rgba(250, 204, 21, 0.45)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, plot.y + plot.h);
      ctx.lineTo(cx, cy);
      ctx.lineTo(plot.x, cy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#facc15';
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 5.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.fillStyle = pal.axisTitle;
      ctx.textAlign = cx > plot.x + plot.w * 0.6 ? 'right' : 'left';
      ctx.fillText(
        `Prec=${(currentMetrics.precision * 100).toFixed(0)}%, Rec=${(currentMetrics.recall * 100).toFixed(0)}%`,
        cx + (cx > plot.x + plot.w * 0.6 ? -10 : 10),
        Math.max(plot.y + 14, cy - 8)
      );
    }

    this._drawHoverDotTooltip(ctx, pal);
    ctx.restore();
  }

  _drawUnitAxes(ctx, plot, pal, labels) {
    ctx.strokeStyle = pal.gridStroke;
    ctx.lineWidth = 1;
    for (const v of [0.25, 0.5, 0.75, 1.0]) {
      const sx = this.toX(v);
      const sy = this.toY(v);
      ctx.beginPath();
      ctx.moveTo(sx, plot.y);
      ctx.lineTo(sx, plot.y + plot.h);
      ctx.moveTo(plot.x, sy);
      ctx.lineTo(plot.x + plot.w, sy);
      ctx.stroke();
    }

    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(plot.x, plot.y);
    ctx.lineTo(plot.x, plot.y + plot.h);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
    ctx.stroke();

    ctx.fillStyle = pal.tickText;
    ctx.font = '500 10px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    for (const xt of [0, 0.25, 0.5, 0.75, 1]) {
      ctx.fillText(xt === 0 || xt === 1 ? String(xt) : xt.toFixed(2), this.toX(xt), plot.y + plot.h + 14);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yt of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
      ctx.fillText(yt === 0 || yt === 1 ? String(yt) : yt.toFixed(1), plot.x - 7, this.toY(yt));
    }

    ctx.fillStyle = pal.axisTitle;
    ctx.font = '600 10.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(labels.header, plot.x, 15);

    ctx.font = '500 11.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(labels.xLabel, plot.x + plot.w * 0.5, this.height - 8);

    ctx.save();
    ctx.translate(15, plot.y + plot.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(labels.yLabel, 0, 0);
    ctx.restore();
  }

  _drawHoverDotTooltip(ctx, pal) {
    if (this.hoveredPreset) {
      const pm = this.hoveredPreset;
      const txt = `Click to load ${pm.id === 'nb' ? 'Naive Bayes' : 'Logistic Reg.'} (Sens=${(pm.stats.sensitivity * 100).toFixed(0)}%, Spec=${(pm.stats.specificity * 100).toFixed(0)}%)`;
      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      const bw = ctx.measureText(txt).width + 14;
      const bx = Math.min(this.width - bw - 8, Math.max(8, pm.sx - bw * 0.5));
      const by = pm.sy > 42 ? pm.sy - 28 : pm.sy + 12;
      ctx.fillStyle = pal.tooltipBg;
      roundRect(ctx, bx, by, bw, 20, 5);
      ctx.fill();
      ctx.strokeStyle = pal.tooltipBorder;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = pal.tooltipPrimary;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(txt, bx + 7, by + 10);
      return;
    }

    if (!this.hoveredDot) return;
    const d = this.hoveredDot;
    const txt =
      d.mode === 'pr'
        ? `T=${d.threshold.toFixed(3)} → Prec=${(d.precision * 100).toFixed(0)}%, Rec=${(d.recall * 100).toFixed(0)}% (FP=${d.fp})`
        : `T=${d.threshold.toFixed(3)} → FPR=${d.fpr.toFixed(2)}, TPR=${d.tpr.toFixed(2)} (TP=${d.tp}, FP=${d.fp})`;
    ctx.font = '600 10px "SF Mono", Menlo, monospace';
    const bw = ctx.measureText(txt).width + 14;
    const bx = Math.min(this.width - bw - 8, Math.max(8, d.sx - bw * 0.5));
    const by = d.sy > 42 ? d.sy - 28 : d.sy + 12;
    ctx.fillStyle = pal.tooltipBg;
    roundRect(ctx, bx, by, bw, 20, 5);
    ctx.fill();
    ctx.strokeStyle = pal.tooltipBorder;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = pal.tooltipPrimary;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(txt, bx + 7, by + 10);
  }
}

/**
 * Clickable Compact 4-Metric Live Bar Gauge in Bottom Control Dock
 */
export class EvalMetricBarsRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 240;
    this.height = 68;
    this.disp = { tpr: 0.8, specificity: 0.75, precision: 0.8, fpr: 0.25 };
    this.hoveredIdx = -1;
    this._setupInteraction();
    this.resize();
  }

  _setupInteraction() {
    const keys = ['sensitivity', 'specificity', 'precision', 'fpr'];
    const rowAt = (e) => {
      const r = this.canvas.getBoundingClientRect();
      const h = r.height > 10 ? r.height : this.height;
      const y = e.clientY - r.top;
      const rowH = (h - 8) / 4;
      const idx = Math.floor((y - 4) / Math.max(1, rowH));
      return idx >= 0 && idx < 4 ? idx : -1;
    };

    this.canvas.addEventListener('pointermove', (e) => {
      this.hoveredIdx = rowAt(e);
      this.canvas.style.cursor = this.hoveredIdx >= 0 ? 'pointer' : 'default';
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.hoveredIdx = -1;
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      const idx = rowAt(e);
      if (idx >= 0) {
        this.callbacks.onSelectMetric?.(keys[idx]);
      }
    });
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

  render(metrics, dt = 0.016, activeSpotlight = null) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const ease = 1 - Math.exp(-12 * dt);
    for (const k of ['tpr', 'specificity', 'precision', 'fpr']) {
      this.disp[k] += ((metrics[k] ?? 0) - this.disp[k]) * ease;
    }

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    const items = [
      { key: 'sensitivity', label: 'TPR/Rec', val: this.disp.tpr, color: '#38bdf8' },
      { key: 'specificity', label: 'Spec', val: this.disp.specificity, color: '#a78bfa' },
      { key: 'precision', label: 'Prec', val: this.disp.precision, color: '#10b981' },
      { key: 'fpr', label: 'FPR', val: this.disp.fpr, color: '#f43f5e' }
    ];

    const labelW = 54;
    const pctW = 38;
    const barW = Math.max(30, this.width - labelW - pctW - 14);
    const rowH = (this.height - 8) / 4;

    ctx.font = '600 9.5px "SF Mono", Menlo, monospace';
    ctx.textBaseline = 'middle';

    items.forEach((it, idx) => {
      const cy = 4 + rowH * (idx + 0.5);
      const isHi = activeSpotlight === it.key || this.hoveredIdx === idx;

      if (isHi) {
        ctx.fillStyle = pal.isLight ? 'rgba(56, 189, 248, 0.12)' : 'rgba(56, 189, 248, 0.14)';
        roundRect(ctx, 3, cy - rowH * 0.46, this.width - 6, rowH * 0.92, 4);
        ctx.fill();
      }

      ctx.fillStyle = isHi ? pal.axisTitle : pal.tickText;
      ctx.textAlign = 'left';
      ctx.fillText(it.label, 8, cy);

      ctx.fillStyle = pal.isLight ? 'rgba(15, 23, 42, 0.08)' : 'rgba(148, 163, 184, 0.15)';
      roundRect(ctx, labelW, cy - 4, barW, 8, 4);
      ctx.fill();

      const fillW = Math.max(2, Math.min(1, it.val) * barW);
      ctx.fillStyle = it.color;
      roundRect(ctx, labelW, cy - 4, fillW, 8, 4);
      ctx.fill();

      ctx.fillStyle = pal.axisTitle;
      ctx.textAlign = 'right';
      ctx.fillText(`${(it.val * 100).toFixed(0)}%`, this.width - 7, cy);
    });

    ctx.restore();
  }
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
