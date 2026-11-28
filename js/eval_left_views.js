// Left-Column Interactive Views for Model Evaluation:
// 1. EvalThresholdCanvasRenderer: Logistic Regression S-Curve with Draggable Threshold Bar & Clickable CV Split Diagram
// 2. ConfusionMatrixView: Interactive 2x2 / 3x3 / Side-by-Side / Orientation-Flippable Confusion Matrix with Formula Spotlights!

import { logisticCurveProb, MULTICLASS_MOVIE_MATRIX, computeMetricsFromCounts } from './eval_math.js';
import { getCanvasPalette } from './theme.js';

export class EvalThresholdCanvasRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 620;
    this.height = 245;
    this.padding = { top: 24, right: 32, bottom: 38, left: 54 };

    this.isDraggingThreshold = false;
    this.hoveredSample = null;
    this.cvHitBoxes = [];
    this.hoveredCVModel = null;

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
      w: Math.max(50, this.width - this.padding.left - this.padding.right),
      h: Math.max(50, this.height - this.padding.top - this.padding.bottom)
    };
  }

  toX(xVal) {
    const p = this.getPlotRect();
    return p.x + (xVal / 100) * p.w;
  }

  toY(prob) {
    const p = this.getPlotRect();
    return p.y + p.h - prob * p.h;
  }

  fromY(py) {
    const p = this.getPlotRect();
    return clamp((p.y + p.h - py) / p.h, 0, 1);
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
      if (!this.lastState) return;
      const pos = getPos(e);

      if (this.lastState.mode === 'cv_split') {
        for (const box of this.cvHitBoxes) {
          if (pos.x >= box.x && pos.x <= box.x + box.w && pos.y >= box.y && pos.y <= box.y + box.h) {
            this.callbacks.onSelectCVModel?.(box.id);
            return;
          }
        }
        return;
      }

      const plot = this.getPlotRect();
      if (pos.x >= plot.x - 14 && pos.x <= this.width - 4 && pos.y >= plot.y - 14 && pos.y <= plot.y + plot.h + 14) {
        this.isDraggingThreshold = true;
        try {
          this.canvas.setPointerCapture(e.pointerId);
        } catch (_) {}
        this.callbacks.onThresholdChange?.(this.fromY(pos.y));
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.lastState) return;
      const pos = getPos(e);

      if (this.lastState.mode === 'cv_split') {
        let hit = null;
        for (const box of this.cvHitBoxes) {
          if (pos.x >= box.x && pos.x <= box.x + box.w && pos.y >= box.y && pos.y <= box.y + box.h) {
            hit = box.id;
            break;
          }
        }
        this.hoveredCVModel = hit;
        this.canvas.style.cursor = hit ? 'pointer' : 'default';
        return;
      }

      if (this.isDraggingThreshold) {
        this.callbacks.onThresholdChange?.(this.fromY(pos.y));
        this.canvas.style.cursor = 'ns-resize';
        return;
      }

      const threshY = this.toY(this.lastState.threshold);
      let bestS = null;
      let bestD = 14;
      for (const s of this.lastState.classifiedSamples || []) {
        if (s.isBulkNegative && s.id % 5 !== 0) continue;
        const d = Math.hypot(pos.x - this.toX(s.x), pos.y - this.toY(s.prob));
        if (d < bestD) {
          bestD = d;
          bestS = s;
        }
      }
      this.hoveredSample = bestS;

      if (Math.abs(pos.y - threshY) < 14) {
        this.canvas.style.cursor = 'ns-resize';
      } else if (bestS) {
        this.canvas.style.cursor = 'ns-resize';
      } else {
        this.canvas.style.cursor = 'crosshair';
      }
    });

    const stop = () => {
      this.isDraggingThreshold = false;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
    this.canvas.addEventListener('pointerleave', () => {
      if (!this.isDraggingThreshold) this.hoveredSample = null;
      this.hoveredCVModel = null;
    });
  }

  render(state) {
    this.lastState = state;
    if (state.mode === 'cv_split') {
      this._renderCVSplitDiagram(state);
    } else {
      this.cvHitBoxes = [];
      this._renderLogisticThreshold(state);
    }
  }

  _renderCVSplitDiagram(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const w = this.width;
    const h = this.height;
    const {
      activeModel = 'nb',
      nbSummary = { tp: 142, tn: 110 },
      lrSummary = { tp: 137, tn: 115 }
    } = state;

    this.cvHitBoxes = [];

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, w, h);

    // 1. Left: Heart Disease Dataset Card
    const dBox = { x: 18, y: 24, w: Math.min(185, w * 0.31), h: h - 44 };
    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, dBox.x, dBox.y, dBox.w, dBox.h, 10);
    ctx.fill();
    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = '#10b981';
    roundRect(ctx, dBox.x, dBox.y, dBox.w, 26, 10);
    ctx.fill();
    ctx.fillStyle = '#04130d';
    ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Heart Disease Dataset (303)', dBox.x + dBox.w * 0.5, dBox.y + 17);

    const rows = [
      ['Chest', 'Circ', 'Art.', 'Wt', 'HD?'],
      ['No', 'No', 'No', '125', 'No'],
      ['Yes', 'Yes', 'Yes', '180', 'Yes'],
      ['Yes', 'Yes', 'No', '210', 'No'],
      ['No', 'Yes', 'Yes', '195', 'Yes']
    ];
    ctx.font = '500 9.5px "SF Mono", Menlo, monospace';
    rows.forEach((r, ri) => {
      const ry = dBox.y + 42 + ri * 23;
      if (ry > dBox.y + dBox.h - 10) return;
      if (ri > 0) {
        ctx.fillStyle = ri <= 2 ? 'rgba(56, 189, 248, 0.10)' : 'rgba(245, 158, 11, 0.12)';
        ctx.fillRect(dBox.x + 6, ry - 11, dBox.w - 12, 19);
      }
      const colW = (dBox.w - 16) / 5;
      r.forEach((cell, ci) => {
        if (ci === 4 && ri > 0) {
          ctx.fillStyle = cell === 'Yes' ? '#3b82f6' : '#ef4444';
        } else {
          ctx.fillStyle = ri === 0 ? pal.mutedText : pal.axisTitle;
        }
        ctx.fillText(cell, dBox.x + 8 + colW * (ci + 0.5), ry + 2);
      });
    });

    // 2. Middle: 2-Block Split (Block 1: Cross-Validation Train | Block 2: Held-Out Test)
    const midX = dBox.x + dBox.w + 24;
    const bW = Math.min(165, w * 0.27);
    const bH = (h - 58) * 0.5;
    const b1 = { x: midX, y: 24, w: bW, h: bH };
    const b2 = { x: midX, y: 34 + bH, w: bW, h: bH };

    drawArrow(ctx, dBox.x + dBox.w + 4, dBox.y + dBox.h * 0.35, b1.x - 4, b1.y + b1.h * 0.5, '#38bdf8');
    drawArrow(ctx, dBox.x + dBox.w + 4, dBox.y + dBox.h * 0.68, b2.x - 4, b2.y + b2.h * 0.5, '#f59e0b');

    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, b1.x, b1.y, b1.w, b1.h, 9);
    ctx.fill();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.fillStyle = pal.isLight ? '#0369a1' : '#7dd3fc';
    ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText('Block 1: Train + CV', b1.x + b1.w * 0.5, b1.y + 22);
    ctx.fillStyle = pal.tickText;
    ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText('Optimize Naive Bayes &', b1.x + b1.w * 0.5, b1.y + 41);
    ctx.fillText('Logistic Regression', b1.x + b1.w * 0.5, b1.y + 55);

    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, b2.x, b2.y, b2.w, b2.h, 9);
    ctx.fill();
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.fillStyle = pal.isLight ? '#b45309' : '#fcd34d';
    ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText('Block 2: Held-Out Test', b2.x + b2.w * 0.5, b2.y + 22);
    ctx.fillStyle = pal.tickText;
    ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText('Unseen patients → Build', b2.x + b2.w * 0.5, b2.y + 41);
    ctx.fillText('Confusion Matrix & ROC!', b2.x + b2.w * 0.5, b2.y + 55);

    // 3. Right: Clickable Candidate Models!
    const rX = midX + bW + 22;
    const rW = Math.max(95, w - rX - 16);
    if (rW > 80) {
      const m1 = { x: rX, y: 24, w: rW, h: bH };
      const m2 = { x: rX, y: 34 + bH, w: rW, h: bH };

      this.cvHitBoxes.push({ id: 'nb', ...m1 });
      this.cvHitBoxes.push({ id: 'lr', ...m2 });

      drawArrow(ctx, b2.x + b2.w + 4, b2.y + b2.h * 0.35, m1.x - 4, m1.y + m1.h * 0.5, '#60a5fa');
      drawArrow(ctx, b2.x + b2.w + 4, b2.y + b2.h * 0.65, m2.x - 4, m2.y + m2.h * 0.5, '#f43f5e');

      // Naive Bayes clickable card
      const nbActive = activeModel === 'nb';
      const nbHover = this.hoveredCVModel === 'nb';
      ctx.fillStyle = nbActive
        ? pal.isLight ? 'rgba(59, 130, 246, 0.12)' : 'rgba(59, 130, 246, 0.16)'
        : pal.nodeCardBg;
      roundRect(ctx, m1.x, m1.y, m1.w, m1.h, 9);
      ctx.fill();
      ctx.strokeStyle = nbActive || nbHover ? '#3b82f6' : pal.axisStroke;
      ctx.lineWidth = nbActive ? 2.4 : nbHover ? 1.8 : 1.2;
      ctx.stroke();
      ctx.fillStyle = pal.isLight ? '#1d4ed8' : '#93c5fd';
      ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText(nbActive ? '● Naive Bayes' : 'Naive Bayes', m1.x + m1.w * 0.5, m1.y + 22);
      ctx.fillStyle = pal.tickText;
      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.fillText(`TP=${nbSummary.tp}  TN=${nbSummary.tn}`, m1.x + m1.w * 0.5, m1.y + 43);
      ctx.font = '500 9px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.mutedText;
      ctx.fillText('Click to load matrix', m1.x + m1.w * 0.5, m1.y + 60);

      // Logistic Regression clickable card
      const lrActive = activeModel === 'lr';
      const lrHover = this.hoveredCVModel === 'lr';
      ctx.fillStyle = lrActive
        ? pal.isLight ? 'rgba(244, 63, 94, 0.11)' : 'rgba(244, 63, 94, 0.16)'
        : pal.nodeCardBg;
      roundRect(ctx, m2.x, m2.y, m2.w, m2.h, 9);
      ctx.fill();
      ctx.strokeStyle = lrActive || lrHover ? '#f43f5e' : pal.axisStroke;
      ctx.lineWidth = lrActive ? 2.4 : lrHover ? 1.8 : 1.2;
      ctx.stroke();
      ctx.fillStyle = pal.isLight ? '#be123c' : '#fda4af';
      ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText(lrActive ? '● Logistic Regression' : 'Logistic Regression', m2.x + m2.w * 0.5, m2.y + 22);
      ctx.fillStyle = pal.tickText;
      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.fillText(`TP=${lrSummary.tp}  TN=${lrSummary.tn}`, m2.x + m2.w * 0.5, m2.y + 43);
      ctx.font = '500 9px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = pal.mutedText;
      ctx.fillText('Click to load matrix', m2.x + m2.w * 0.5, m2.y + 60);
    }

    ctx.restore();
  }

  _renderLogisticThreshold(state) {
    const ctx = this.ctx;
    const pal = getCanvasPalette();
    const {
      threshold = 0.5,
      classifiedSamples = [],
      imbalanced = false,
      highlightFalseCalls = true
    } = state;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    const threshY = this.toY(threshold);

    // 1. Shaded Positive Prediction Region (Above Threshold) & Negative Region (Below Threshold)
    ctx.fillStyle = pal.isLight ? 'rgba(59, 130, 246, 0.10)' : 'rgba(56, 189, 248, 0.11)';
    ctx.fillRect(plot.x, plot.y, plot.w, Math.max(0, threshY - plot.y));

    ctx.fillStyle = pal.isLight ? 'rgba(244, 63, 94, 0.08)' : 'rgba(244, 63, 94, 0.10)';
    ctx.fillRect(plot.x, threshY, plot.w, Math.max(0, plot.y + plot.h - threshY));

    if (threshY - plot.y > 18) {
      ctx.fillStyle = pal.isLight ? 'rgba(29, 78, 216, 0.7)' : 'rgba(125, 211, 252, 0.72)';
      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText('▲ Predicted: YES (Loves Troll 2)', plot.x + 8, plot.y + 13);
    }
    if (plot.y + plot.h - threshY > 18) {
      ctx.fillStyle = pal.isLight ? 'rgba(190, 18, 60, 0.7)' : 'rgba(253, 164, 175, 0.72)';
      ctx.font = '600 10px "SF Mono", Menlo, monospace';
      ctx.textAlign = 'right';
      ctx.fillText('▼ Predicted: NO (Does Not Love)', plot.x + plot.w - 8, plot.y + plot.h - 7);
    }

    // 2. Axes
    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(plot.x, plot.y);
    ctx.lineTo(plot.x, plot.y + plot.h);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
    ctx.stroke();

    ctx.fillStyle = pal.tickText;
    ctx.font = '500 10.5px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yt of [0, 0.25, 0.5, 0.75, 1.0]) {
      ctx.fillText(yt.toFixed(2), plot.x - 7, this.toY(yt));
    }

    ctx.fillStyle = pal.axisTitle;
    ctx.font = '500 11.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      imbalanced ? 'Popcorn (g) · Imbalanced Data (3 Yes vs. 201 No!)' : 'Popcorn (g) · Click or Drag Threshold Bar Up / Down!',
      plot.x + plot.w * 0.5,
      this.height - 9
    );

    // 3. Logistic Regression S-Curve
    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y - 2, plot.w, plot.h + 4);
    ctx.clip();

    ctx.strokeStyle = pal.isLight ? '#4f46e5' : '#818cf8';
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    for (let i = 0; i <= 72; i++) {
      const xv = (i / 72) * 100;
      const pv = logisticCurveProb(xv, imbalanced);
      const sx = this.toX(xv);
      const sy = this.toY(pv);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // 4. Draggable Horizontal Threshold Line
    ctx.strokeStyle = pal.isLight ? '#0f172a' : '#f8fafc';
    ctx.lineWidth = 2.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(plot.x, threshY);
    ctx.lineTo(plot.x + plot.w, threshY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();

    // Threshold Handle Pill on Right Edge
    const tLabel = `↕ Cutoff = ${threshold.toFixed(3).replace(/0+$/, '').replace(/\.$/, '.0')}`;
    ctx.font = '700 10.5px "SF Mono", Menlo, monospace';
    const tw = ctx.measureText(tLabel).width + 14;
    const pillX = plot.x + plot.w - tw - 6;
    const pillY = clamp(threshY - 11, plot.y + 2, plot.y + plot.h - 22);
    ctx.fillStyle = pal.isLight ? '#0f172a' : '#f59e0b';
    roundRect(ctx, pillX, pillY, tw, 20, 5);
    ctx.fill();
    ctx.fillStyle = pal.isLight ? '#ffffff' : '#05070c';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(tLabel, pillX + 7, pillY + 10);

    // 5. Classified Sample Dots
    for (const s of classifiedSamples) {
      const sx = this.toX(s.x);
      const sy = this.toY(s.prob) + (s.isBulkNegative ? ((s.id % 7) - 3) * 1.4 : 0);
      const isWrong = s.outcome === 'FP' || s.outcome === 'FN';
      const r = s.isBulkNegative ? 3.3 : 6.0;

      if (isWrong && !s.isBulkNegative && highlightFalseCalls) {
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(sx, sy, r + 4.2, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = s.actual === 1 ? '#38bdf8' : '#fb7185';
      ctx.strokeStyle = pal.isLight ? '#0f172a' : '#1e293b';
      ctx.lineWidth = s.isBulkNegative ? 0.7 : 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (!imbalanced && highlightFalseCalls && isWrong) {
        ctx.font = '600 9.5px "SF Mono", Menlo, monospace';
        const tag = `${s.outcome} (${s.prob.toFixed(2)})`;
        ctx.fillStyle = pal.isLight ? '#b45309' : '#fde047';
        ctx.textAlign = 'center';
        ctx.fillText(tag, sx, sy + (s.outcome === 'FP' ? 15 : -13));
      }
    }

    // Hover Tooltip
    if (this.hoveredSample) {
      const hs = this.hoveredSample;
      const sx = this.toX(hs.x);
      const sy = this.toY(hs.prob);
      const txt = `p=${hs.prob.toFixed(3)} | Actual:${hs.actual ? 'Yes' : 'No'} | Pred:${hs.pred ? 'Yes' : 'No'} (${hs.outcome})`;
      ctx.font = '600 10.5px "SF Mono", Menlo, monospace';
      const bw = ctx.measureText(txt).width + 14;
      const bx = clamp(sx - bw * 0.5, 8, this.width - bw - 8);
      const by = sy > 45 ? sy - 30 : sy + 14;
      ctx.fillStyle = pal.tooltipBg;
      roundRect(ctx, bx, by, bw, 22, 6);
      ctx.fill();
      ctx.strokeStyle = pal.tooltipBorder;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = pal.tooltipPrimary;
      ctx.textAlign = 'left';
      ctx.fillText(txt, bx + 7, by + 11);
    }

    ctx.restore();
  }
}

/**
 * Interactive DOM Confusion Matrix Renderer
 * - Signature-guarded DOM updates so 60fps animations NEVER destroy DOM nodes mid-click!
 * - Interactive 2x2 cells, + / - steppers, 3x3 clickable movie cells, & clickable side-by-side comparison cards!
 */
export class ConfusionMatrixView {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    this.lastRenderSig = null;
    this.selected3x3 = null; // { r, c }
  }

  invalidate() {
    this.lastRenderSig = null;
  }

  render(state) {
    const {
      matrixMode = '2x2',
      counts = { tp: 142, fn: 22, fp: 29, tn: 110 },
      comparePair = null,
      flippedOrientation = false,
      spotlightMetric = null,
      editableCells = false,
      positiveLabel = 'Yes (Positive)',
      negativeLabel = 'No (Negative)'
    } = state;

    const pairSig = comparePair
      ? `${comparePair.left.tp},${comparePair.left.tn}|${comparePair.right.tp},${comparePair.right.tn}`
      : '';
    const sel3 = this.selected3x3 ? `${this.selected3x3.r},${this.selected3x3.c}` : '';
    const sig = [
      matrixMode,
      counts.tp,
      counts.fn,
      counts.fp,
      counts.tn,
      flippedOrientation ? 1 : 0,
      spotlightMetric || '',
      editableCells ? 1 : 0,
      positiveLabel,
      negativeLabel,
      pairSig,
      sel3
    ].join('|');

    if (sig === this.lastRenderSig) return;
    this.lastRenderSig = sig;

    if (matrixMode === '3x3') {
      this._render3x3Movie();
      return;
    }

    if (matrixMode === 'compare' && comparePair) {
      this._renderSideBySide(comparePair);
      return;
    }

    const topAxisTitle = flippedOrientation ? 'Actual (Known Truth)' : 'Predicted';
    const sideAxisTitle = flippedOrientation ? 'Predicted' : 'Actual';

    const r1c1 = { key: 'tp', val: counts.tp, name: 'True Positives (TP)', tone: 'tp' };
    const r1c2 = flippedOrientation
      ? { key: 'fp', val: counts.fp, name: 'False Positives (FP)', tone: 'fp' }
      : { key: 'fn', val: counts.fn, name: 'False Negatives (FN)', tone: 'fn' };
    const r2c1 = flippedOrientation
      ? { key: 'fn', val: counts.fn, name: 'False Negatives (FN)', tone: 'fn' }
      : { key: 'fp', val: counts.fp, name: 'False Positives (FP)', tone: 'fp' };
    const r2c2 = { key: 'tn', val: counts.tn, name: 'True Negatives (TN)', tone: 'tn' };

    const spotMap = {
      sensitivity: { num: ['tp'], den: ['tp', 'fn'], eq: 'Sensitivity = Recall = TPR = TP / (TP + FN)' },
      specificity: { num: ['tn'], den: ['tn', 'fp'], eq: 'Specificity = TN / (TN + FP)' },
      precision: { num: ['tp'], den: ['tp', 'fp'], eq: 'Precision = TP / (TP + FP)' },
      fpr: { num: ['fp'], den: ['fp', 'tn'], eq: 'FPR = FP / (FP + TN) = 1 − Specificity' }
    };
    const spot = spotlightMetric ? spotMap[spotlightMetric] : null;
    const metrics = computeMetricsFromCounts(counts);

    let liveEqStr = '';
    if (spotlightMetric === 'sensitivity') {
      liveEqStr = `${counts.tp} / (${counts.tp} + ${counts.fn}) = ${(metrics.sensitivity * 100).toFixed(1)}%`;
    } else if (spotlightMetric === 'specificity') {
      liveEqStr = `${counts.tn} / (${counts.tn} + ${counts.fp}) = ${(metrics.specificity * 100).toFixed(1)}%`;
    } else if (spotlightMetric === 'precision') {
      liveEqStr = `${counts.tp} / (${counts.tp} + ${counts.fp}) = ${(metrics.precision * 100).toFixed(1)}%`;
    } else if (spotlightMetric === 'fpr') {
      liveEqStr = `${counts.fp} / (${counts.fp} + ${counts.tn}) = ${(metrics.fpr * 100).toFixed(1)}%`;
    }

    const renderCell = (cell) => {
      const isNum = spot && spot.num.includes(cell.key);
      const isDen = spot && spot.den.includes(cell.key);
      const isDim = spot && !isDen;

      let extraClass = '';
      if (isNum) extraClass = 'cm-spot-num';
      else if (isDen) extraClass = 'cm-spot-den';
      else if (isDim) extraClass = 'cm-spot-dim';

      const stepBtns = editableCells
        ? `<div class="cm-step-btns">
             <button type="button" data-adj="${cell.key}" data-delta="-1" title="Decrease ${cell.key.toUpperCase()}">−</button>
             <button type="button" data-adj="${cell.key}" data-delta="1" title="Increase ${cell.key.toUpperCase()}">+</button>
           </div>`
        : '';

      return `
        <div class="cm-cell cm-${cell.tone} ${extraClass}" data-cell="${cell.key}" title="Click to spotlight formula using ${cell.name}">
          <div class="cm-cell-val">${cell.val}</div>
          <div class="cm-cell-lbl">${cell.name}</div>
          ${stepBtns}
        </div>
      `;
    };

    this.container.innerHTML = `
      <div class="cm-wrapper">
        <div class="cm-grid-2x2">
          <div class="cm-corner">
            ${flippedOrientation ? '<span class="cm-warn-pill">⚠️ Flipped!</span>' : ''}
          </div>
          <div class="cm-top-banner" style="grid-column: 2 / 4;">${topAxisTitle}</div>

          <div class="cm-corner"></div>
          <div class="cm-col-hdr">${positiveLabel}</div>
          <div class="cm-col-hdr">${negativeLabel}</div>

          <div class="cm-row-hdr"><span class="cm-side-tag">${sideAxisTitle}:</span> ${positiveLabel}</div>
          ${renderCell(r1c1)}
          ${renderCell(r1c2)}

          <div class="cm-row-hdr"><span class="cm-side-tag">${sideAxisTitle}:</span> ${negativeLabel}</div>
          ${renderCell(r2c1)}
          ${renderCell(r2c2)}
        </div>

        <div class="cm-formula-strip">
          ${
            spot
              ? `<span><strong>${spot.eq}</strong></span><span class="cm-formula-res">${liveEqStr}</span>`
              : `<span>Click any cell to spotlight · TPR: <strong>${(metrics.tpr * 100).toFixed(0)}%</strong> · Spec: <strong>${(metrics.specificity * 100).toFixed(0)}%</strong> · Prec: <strong>${(metrics.precision * 100).toFixed(0)}%</strong> · FPR: <strong>${(metrics.fpr * 100).toFixed(0)}%</strong></span>`
          }
        </div>
      </div>
    `;

    this.container.querySelectorAll('[data-adj]').forEach((btn) => {
      btn.addEventListener('pointerdown', (e) => {
        e.stopPropagation();
      });
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const key = btn.getAttribute('data-adj');
        const delta = parseInt(btn.getAttribute('data-delta'), 10);
        this.callbacks.onAdjustCell?.(key, delta);
      });
    });

    this.container.querySelectorAll('.cm-cell').forEach((el) => {
      el.addEventListener('click', () => {
        const key = el.getAttribute('data-cell');
        this.callbacks.onClickCell?.(key);
      });
    });
  }

  _render3x3Movie() {
    const { classes, counts } = MULTICLASS_MOVIE_MATRIX;
    const sel = this.selected3x3;
    let rowsHtml = '';
    for (let r = 0; r < 3; r++) {
      rowsHtml += `<div class="cm-row-hdr"><span class="cm-side-tag">Actual:</span> ${classes[r]}</div>`;
      for (let c = 0; c < 3; c++) {
        const isDiag = r === c;
        const isSelected = sel && sel.r === r && sel.c === c;
        const spotCls = isSelected ? 'cm-spot-num' : sel ? 'cm-spot-dim' : '';
        rowsHtml += `
          <div class="cm-cell ${isDiag ? 'cm-tp' : 'cm-fn'} ${spotCls}" data-r3="${r}" data-c3="${c}" style="padding: 3px 6px;">
            <div class="cm-cell-val" style="font-size: 15.5px;">${counts[r][c]}</div>
            <div class="cm-cell-lbl" style="font-size: 9.5px;">${isDiag ? 'Correct ✓' : 'Misclassified'}</div>
          </div>
        `;
      }
    }

    let stripHtml = `<span>Click any cell · Diagonal (Blue) = <strong>142 + 110 + 95 = 347</strong> correct out of 446 movie fans!</span>`;
    if (sel) {
      const v = counts[sel.r][sel.c];
      if (sel.r === sel.c) {
        stripHtml = `<span><strong>Actual "${classes[sel.r]}" → Predicted "${classes[sel.c]}"</strong></span><span class="cm-formula-res">${v} Correct ✓</span>`;
      } else {
        stripHtml = `<span><strong>Actual "${classes[sel.r]}" misclassified as "${classes[sel.c]}"</strong></span><span class="cm-formula-res">${v} Errors ✗</span>`;
      }
    }

    this.container.innerHTML = `
      <div class="cm-wrapper">
        <div class="cm-grid-3x3">
          <div class="cm-corner"></div>
          <div class="cm-top-banner" style="grid-column: 2 / 5;">Predicted Favorite Movie (3 Classes → 3×3 Matrix!)</div>
          <div class="cm-corner"></div>
          <div class="cm-col-hdr">${classes[0]}</div>
          <div class="cm-col-hdr">${classes[1]}</div>
          <div class="cm-col-hdr">${classes[2]}</div>
          ${rowsHtml}
        </div>
        <div class="cm-formula-strip">${stripHtml}</div>
      </div>
    `;

    this.container.querySelectorAll('[data-r3]').forEach((el) => {
      el.addEventListener('click', () => {
        const r = parseInt(el.getAttribute('data-r3'), 10);
        const c = parseInt(el.getAttribute('data-c3'), 10);
        if (this.selected3x3 && this.selected3x3.r === r && this.selected3x3.c === c) {
          this.selected3x3 = null;
        } else {
          this.selected3x3 = { r, c };
        }
        this.lastRenderSig = null;
        this._render3x3Movie();
      });
    });
  }

  _renderSideBySide(pair) {
    const renderMini = (m, sideKey) => {
      const st = computeMetricsFromCounts(m);
      return `
        <div class="cm-mini-card" data-pick-side="${sideKey}" title="Click to inspect ${m.name} in full 2×2 view">
          <div class="cm-mini-title">${m.name}</div>
          <div class="cm-mini-grid">
            <div></div><div class="cm-mini-hdr">Pred Yes</div><div class="cm-mini-hdr">Pred No</div>
            <div class="cm-mini-hdr">Act Yes</div>
            <div class="cm-mini-val cm-tp"><strong>${m.tp}</strong> <small>TP</small></div>
            <div class="cm-mini-val cm-fn">${m.fn} <small>FN</small></div>
            <div class="cm-mini-hdr">Act No</div>
            <div class="cm-mini-val cm-fp">${m.fp} <small>FP</small></div>
            <div class="cm-mini-val cm-tn"><strong>${m.tn}</strong> <small>TN</small></div>
          </div>
          <div class="cm-mini-stats">
            Sens: <strong>${(st.sensitivity * 100).toFixed(1)}%</strong> · Spec: <strong>${(st.specificity * 100).toFixed(1)}%</strong> · Prec: <strong>${(st.precision * 100).toFixed(1)}%</strong>
          </div>
        </div>
      `;
    };

    this.container.innerHTML = `
      <div class="cm-wrapper">
        <div class="cm-compare-wrap">
          ${renderMini(pair.left, 'left')}
          ${renderMini(pair.right, 'right')}
        </div>
        <div class="cm-formula-strip">
          <span>NB has higher Sensitivity (<strong>83.0%</strong> vs 81.3%), while LR has higher Specificity (<strong>84.8%</strong> vs 83.3%) · Click either card to inspect!</span>
        </div>
      </div>
    `;

    this.container.querySelectorAll('[data-pick-side]').forEach((card) => {
      card.addEventListener('click', () => {
        const side = card.getAttribute('data-pick-side');
        this.callbacks.onSelectCompareModel?.(side === 'left' ? pair.left : pair.right, side);
      });
    });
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

function drawArrow(ctx, x1, y1, x2, y2, color) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - 7 * Math.cos(ang - 0.45), y2 - 7 * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - 7 * Math.cos(ang + 0.45), y2 - 7 * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
