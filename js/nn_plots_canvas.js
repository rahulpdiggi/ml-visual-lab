// Neural Network Curve Decomposition Renderer (Blue + Orange = Green Squiggle!)
// & SSR Loss Landscape Renderer (1D Pink SSR Curve with Tangent Line + 3D NN Loss Surface!)

import { activate, forwardSingle, computeSSRFast } from './nn_math.js';

export class NNDataCurveRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 640;
    this.height = 300;
    this.padding = { top: 26, right: 28, bottom: 44, left: 52 };

    // Smoothly animated Y-axis domain dynamically framed around all visible curves & points
    this.dispYMin = -0.36;
    this.dispYMax = 2.60;

    this.draggingPointIdx = -1;
    this.isScrubbingDose = false;

    this._setupInteraction();
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = rect.width;
    this.height = rect.height;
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

  toX(dose) {
    const p = this.getPlotRect();
    return p.x + ((dose - -0.04) / 1.08) * p.w;
  }

  toY(val) {
    const p = this.getPlotRect();
    return p.y + p.h - ((val - this.dispYMin) / (this.dispYMax - this.dispYMin)) * p.h;
  }

  fromX(px) {
    const p = this.getPlotRect();
    return -0.04 + ((px - p.x) / p.w) * 1.08;
  }

  fromY(py) {
    const p = this.getPlotRect();
    return this.dispYMin + ((p.y + p.h - py) / p.h) * (this.dispYMax - this.dispYMin);
  }

  _setupInteraction() {
    const getPos = (e) => {
      const r = this.canvas.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.lastState) return;
      const pos = getPos(e);
      const { points, allowPointEdit, pointTool } = this.lastState;

      // Check existing point hit
      let hit = -1;
      for (let i = 0; i < points.length; i++) {
        if (Math.hypot(pos.x - this.toX(points[i].x), pos.y - this.toY(points[i].y)) < 15) {
          hit = i;
          break;
        }
      }

      if (allowPointEdit) {
        if (hit !== -1 && pointTool === 'delete' && points.length > 2) {
          this.callbacks.onDeletePoint?.(hit);
          return;
        }
        if (hit !== -1) {
          this.draggingPointIdx = hit;
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
        if (pointTool === 'add') {
          const nx = clamp(this.fromX(pos.x), 0, 1);
          const ny = clamp(this.fromY(pos.y), -0.2, 1.5);
          this.callbacks.onAddPoint?.({ x: Number(nx.toFixed(2)), y: Number(ny.toFixed(2)) });
          return;
        }
      }

      // Otherwise scrub probeDose across [0, 1]!
      const p = this.getPlotRect();
      if (pos.x >= p.x && pos.x <= p.x + p.w) {
        this.isScrubbingDose = true;
        this.canvas.setPointerCapture(e.pointerId);
        this.callbacks.onScrubDose?.(clamp(this.fromX(pos.x), 0, 1));
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.lastState) return;
      const pos = getPos(e);
      if (this.draggingPointIdx !== -1) {
        const nx = clamp(this.fromX(pos.x), 0, 1);
        const ny = clamp(this.fromY(pos.y), -0.2, 1.5);
        this.callbacks.onMovePoint?.(this.draggingPointIdx, {
          x: Number(nx.toFixed(2)),
          y: Number(ny.toFixed(2))
        });
        return;
      }
      if (this.isScrubbingDose) {
        this.callbacks.onScrubDose?.(clamp(this.fromX(pos.x), 0, 1));
      }
    });

    const stop = () => {
      this.draggingPointIdx = -1;
      this.isScrubbingDose = false;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
  }

  render(state) {
    this.lastState = state;
    const ctx = this.ctx;
    const {
      points,
      params,
      actType = 'softplus',
      probeDose = 0.5,
      blueAlpha = 0,
      blueWeightedMix = 1, // 0 = raw a1(x) up to +2.25, 1 = weighted w3*a1(x) down to -2.93!
      orangeAlpha = 0,
      preBiasGhostAlpha = 0,
      greenAlpha = 1,
      residualAlpha = 0,
      failedModelMode = 'none', // 'none' | 'linear' | 'logistic'
      sweepMaxDose = null, // When set in Ch3/Ch4, draws discrete textbook dots 0, 0.2, ...
      trailSquiggles = [],
      dt = 0.016
    } = state;

    // Dynamically compute Y-domain across all visible curves & data points so NO curve ever clips!
    let minV = -0.05;
    let maxV = 1.15;
    for (const pt of points) {
      if (pt.y < minV) minV = pt.y;
      if (pt.y > maxV) maxV = pt.y;
    }
    for (let s = 0; s <= 32; s++) {
      const sx = s / 32;
      const f = forwardSingle(sx, params, actType);
      if (greenAlpha > 0.02) {
        if (f.yHat < minV) minV = f.yHat;
        if (f.yHat > maxV) maxV = f.yHat;
      }
      if (preBiasGhostAlpha > 0.02) {
        if (f.preBiasSum < minV) minV = f.preBiasSum;
        if (f.preBiasSum > maxV) maxV = f.preBiasSum;
      }
      if (blueAlpha > 0.02) {
        const bv = f.a1 + (f.blue - f.a1) * blueWeightedMix;
        if (bv < minV) minV = bv;
        if (bv > maxV) maxV = bv;
      }
      if (orangeAlpha > 0.02) {
        if (f.orange < minV) minV = f.orange;
        if (f.orange > maxV) maxV = f.orange;
      }
    }
    const ySpan = Math.max(1.2, maxV - minV);
    const targetYMin = minV - ySpan * 0.13;
    const targetYMax = maxV + ySpan * 0.15;
    const ease = 1 - Math.exp(-8.5 * dt);
    this.dispYMin += (targetYMin - this.dispYMin) * ease;
    this.dispYMax += (targetYMax - this.dispYMax) * ease;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    ctx.fillStyle = '#030407';
    ctx.fillRect(0, 0, this.width, this.height);

    const plot = this.getPlotRect();
    this._drawAxes(ctx, plot);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x - 10, plot.y - 10, plot.w + 20, plot.h + 20);
    ctx.clip();

    // 1. Failed Linear / Logistic Baseline Overlay (Chapter 1!)
    if (failedModelMode === 'linear') {
      this._drawSampledCurve(ctx, (x) => 0.33 + 0.0 * x, {
        color: '#f43f5e',
        width: 2.6,
        dashed: true,
        glow: 'rgba(244, 63, 94, 0.22)'
      });
    } else if (failedModelMode === 'logistic') {
      // Classic S-curve rising from 0 at low dose to ~0.85 at medium/high dose (misclassifying High Dose!)
      this._drawSampledCurve(ctx, (x) => 1 / (1 + Math.exp(-(11 * (x - 0.32)))), {
        color: '#a855f7',
        width: 2.8,
        dashed: true,
        glow: 'rgba(168, 85, 247, 0.22)'
      });
    }

    const maxX = sweepMaxDose !== null ? sweepMaxDose : 1.0;

    // 2. Top Hidden Node BLUE Curve (morphs smoothly between raw SoftPlus a1 and flipped w3*a1!)
    if (blueAlpha > 0.01) {
      const blueFn = (x) => {
        const a1 = activate(params.w1 * x + params.b1, actType);
        const weighted = params.w3 * a1;
        return a1 + (weighted - a1) * blueWeightedMix;
      };
      this._drawSampledCurve(ctx, blueFn, {
        color: '#38bdf8',
        width: 2.6,
        alpha: blueAlpha,
        maxX,
        glow: 'rgba(56, 189, 248, 0.20)'
      });

      if (sweepMaxDose !== null) {
        this._drawDiscreteSweepDots(ctx, blueFn, sweepMaxDose, '#38bdf8', blueAlpha);
      }
    }

    // 3. Bottom Hidden Node ORANGE Curve
    if (orangeAlpha > 0.01) {
      const orangeFn = (x) => params.w4 * activate(params.w2 * x + params.b2, actType);
      this._drawSampledCurve(ctx, orangeFn, {
        color: '#fb923c',
        width: 2.6,
        alpha: orangeAlpha,
        maxX,
        glow: 'rgba(251, 146, 60, 0.20)'
      });

      if (sweepMaxDose !== null) {
        this._drawDiscreteSweepDots(ctx, orangeFn, sweepMaxDose, '#fb923c', orangeAlpha);
      }
    }

    // 4. Pre-Bias Sum Ghost Squiggle (blue + orange before adding Final Bias b3!)
    if (preBiasGhostAlpha > 0.01) {
      this._drawSampledCurve(
        ctx,
        (x) => forwardSingle(x, params, actType).preBiasSum,
        {
          color: 'rgba(52, 211, 153, 0.55)',
          width: 2.0,
          alpha: preBiasGhostAlpha,
          dashed: true
        }
      );
    }

    // 5. Past Backprop Step Ghost Squiggles
    for (let i = 0; i < trailSquiggles.length; i++) {
      const tp = trailSquiggles[i];
      const ratio = (i + 1) / (trailSquiggles.length + 1);
      this._drawSampledCurve(
        ctx,
        (x) => forwardSingle(x, tp, actType).yHat,
        {
          color: '#34d399',
          width: 1.5,
          alpha: greenAlpha * ratio * 0.26
        }
      );
    }

    // 6. Main GREEN SQUIGGLE (yHat = blue + orange + b3)!
    if (greenAlpha > 0.01) {
      const greenFn = (x) => forwardSingle(x, params, actType).yHat;
      this._drawSampledCurve(ctx, greenFn, {
        color: '#10b981',
        width: 3.4,
        alpha: greenAlpha,
        maxX,
        glow: 'rgba(16, 185, 129, 0.28)'
      });
    }

    // 7. Vertical SSR Residual Bars & Error Squares (Observed - Predicted)
    if (residualAlpha > 0.01 && greenAlpha > 0.1) {
      for (const pt of points) {
        const pred = forwardSingle(pt.x, params, actType).yHat;
        const sx = this.toX(pt.x);
        const syObs = this.toY(pt.y);
        const syPred = this.toY(pred);
        const side = Math.abs(syPred - syObs) * residualAlpha;

        ctx.fillStyle = `rgba(244, 114, 182, ${(0.16 * residualAlpha).toFixed(3)})`;
        ctx.strokeStyle = `rgba(244, 114, 182, ${(0.75 * residualAlpha).toFixed(3)})`;
        ctx.lineWidth = 1.4;
        if (side > 2) {
          const dir = sx + side > plot.x + plot.w ? -1 : 1;
          ctx.fillRect(dir === 1 ? sx : sx - side, Math.min(syObs, syPred), side, side);
          ctx.strokeRect(dir === 1 ? sx : sx - side, Math.min(syObs, syPred), side, side);
        }

        ctx.strokeStyle = `rgba(251, 113, 133, ${(0.95 * residualAlpha).toFixed(3)})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(sx, syObs);
        ctx.lineTo(sx, syPred);
        ctx.stroke();
      }
    }

    // 8. Interactive Probe Dose Vertical Crosshair & Decomposition Dots
    const fwdProbe = forwardSingle(probeDose, params, actType);
    const pxProbe = this.toX(probeDose);
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.22)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pxProbe, plot.y);
    ctx.lineTo(pxProbe, plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);

      if (blueAlpha > 0.02) {
        const bVal = fwdProbe.a1 + (fwdProbe.blue - fwdProbe.a1) * blueWeightedMix;
        this._drawDot(ctx, pxProbe, this.toY(bVal), '#38bdf8', 4.5, blueAlpha);
      }
        if (orangeAlpha > 0.02) {
          this._drawDot(ctx, pxProbe, this.toY(fwdProbe.orange), '#fb923c', 4.5, orangeAlpha);
        }
          if (greenAlpha > 0.02) {
            this._drawDot(ctx, pxProbe, this.toY(fwdProbe.yHat), '#34d399', 5.5, greenAlpha);
          }

          ctx.restore(); // End clip

          // 9. Observed Data Points (Golden-Coral StatQuest / Manim Orbs!)
          for (const pt of points) {
            const sx = this.toX(pt.x);
            const sy = this.toY(pt.y);
            const halo = ctx.createRadialGradient(sx, sy, 1.5, sx, sy, 14);
            halo.addColorStop(0, 'rgba(253, 224, 71, 0.78)');
            halo.addColorStop(0.45, 'rgba(245, 158, 11, 0.32)');
            halo.addColorStop(1, 'rgba(245, 158, 11, 0)');
            ctx.fillStyle = halo;
            ctx.beginPath();
            ctx.arc(sx, sy, 14, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = '#fde047';
            ctx.strokeStyle = '#b45309';
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }

          // Floating Probe Readout Pill at top-right
          ctx.fillStyle = 'rgba(10, 15, 28, 0.88)';
          ctx.font = '600 10.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
          const probeTxt = `Dose x=${probeDose.toFixed(2)} → ŷ=${fwdProbe.yHat.toFixed(2)}`;
          const tw = ctx.measureText(probeTxt).width + 14;
          ctx.fillRect(plot.x + plot.w - tw, plot.y - 2, tw, 20);
          ctx.fillStyle = '#a7f3d0';
          ctx.textAlign = 'left';
          ctx.fillText(probeTxt, plot.x + plot.w - tw + 7, plot.y + 11);

          ctx.restore();
        }

        _drawAxes(ctx, plot) {
          ctx.save();
          // Zero baseline line y = 0 & y = 1
          const y0 = this.toY(0);
          const y1 = this.toY(1);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.26)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(plot.x, y0);
          ctx.lineTo(plot.x + plot.w, y0);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(148, 163, 184, 0.09)';
          ctx.beginPath();
          ctx.moveTo(plot.x, y1);
          ctx.lineTo(plot.x + plot.w, y1);
          ctx.stroke();

          // Vertical Y-axis at x = 0
          const x0 = this.toX(0);
          ctx.strokeStyle = 'rgba(203, 213, 225, 0.42)';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(x0, plot.y);
          ctx.lineTo(x0, plot.y + plot.h);
          ctx.stroke();

          // X ticks (0, 0.25, 0.5, 0.75, 1)
          ctx.fillStyle = 'rgba(203, 213, 225, 0.8)';
          ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
          ctx.textAlign = 'center';
          for (const xt of [0, 0.25, 0.5, 0.75, 1.0]) {
            const sx = this.toX(xt);
            ctx.fillText(xt === 0 || xt === 0.5 || xt === 1 ? String(xt) : xt.toFixed(2), sx, plot.y + plot.h + 15);
          }

          // Dynamic Y ticks adapted to current [dispYMin, dispYMax]
          const span = this.dispYMax - this.dispYMin;
          const step = span <= 3.4 ? 0.5 : span <= 8.5 ? 1.0 : 2.0;
          const firstTick = Math.ceil(this.dispYMin / step) * step;
          const lastTick = Math.floor(this.dispYMax / step) * step;

          ctx.textAlign = 'right';
          ctx.textBaseline = 'middle';
          for (let yt = firstTick; yt <= lastTick + 1e-6; yt += step) {
            const sy = this.toY(yt);
            if (sy < plot.y + 4 || sy > plot.y + plot.h - 4) continue;
            const lbl = Math.abs(yt) < 1e-6 ? '0' : Number.isInteger(Number(yt.toFixed(2))) ? String(Math.round(yt)) : yt.toFixed(1);
            ctx.fillText(lbl, plot.x - 8, sy);
          }

          ctx.fillStyle = '#e2e8f0';
          ctx.font = '500 12.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('Drug Dose (0 = Low, 0.5 = Medium, 1 = High)', plot.x + plot.w * 0.5, this.height - 8);
          ctx.restore();
        }

        _drawSampledCurve(ctx, fn, opts) {
          const samples = 84;
          const maxX = opts.maxX !== undefined ? opts.maxX : 1.0;
          const minX = 0.0;
          if (maxX < minX) return;

          ctx.save();
          ctx.globalAlpha = opts.alpha !== undefined ? opts.alpha : 1;
          ctx.lineCap = 'round';
          if (opts.dashed) ctx.setLineDash([6, 5]);

          const trace = () => {
            ctx.beginPath();
            for (let i = 0; i <= samples; i++) {
              const x = minX + (i / samples) * (maxX - minX);
              const sx = this.toX(x);
              const sy = this.toY(fn(x));
              if (i === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            }
            ctx.stroke();
          };

          if (opts.glow) {
            ctx.strokeStyle = opts.glow;
            ctx.lineWidth = opts.width * 3.6;
            trace();
          }

          ctx.strokeStyle = opts.color;
          ctx.lineWidth = opts.width;
          trace();
          ctx.restore();
        }

        _drawDiscreteSweepDots(ctx, fn, maxDose, color, alpha) {
          ctx.save();
          ctx.globalAlpha = alpha;
          for (let d = 0; d <= maxDose + 0.001; d += 0.2) {
            const sx = this.toX(d);
            const sy = this.toY(fn(d));
            this._drawDot(ctx, sx, sy, color, 5.2);
          }
          ctx.restore();
        }

          _drawDot(ctx, x, y, color, r, alpha = 1) {
            ctx.save();
            ctx.globalAlpha = alpha;
            ctx.fillStyle = color;
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.restore();
          }
        }

        /**
         * Renders 1D Pink SSR vs. Parameter Curve (with Blue Chain-Rule Tangent Line!)
         * OR 3D Non-Quadratic Neural Network Loss Surface SSR(w3, b3)!
         */
        export class NNLossRenderer {
          constructor(canvas, callbacks = {}) {
            this.canvas = canvas;
            this.ctx = canvas.getContext('2d');
            this.callbacks = callbacks;

            this.dpr = Math.min(window.devicePixelRatio || 1, 2);
            this.width = 480;
            this.height = 250;

            this.azimuth = -0.85;
            this.elevation = 0.58;
            this.isDragging = false;
            this.lastPos = { x: 0, y: 0 };

            this._setupInteraction();
            this.resize();
          }

          resize() {
            const rect = this.canvas.getBoundingClientRect();
            if (rect.width < 10 || rect.height < 10) return;
            this.dpr = Math.min(window.devicePixelRatio || 1, 2);
            this.width = rect.width;
            this.height = rect.height;
            this.canvas.width = Math.round(this.width * this.dpr);
            this.canvas.height = Math.round(this.height * this.dpr);
          }

          _getParamWindow(paramKey, curVal) {
            const windows = {
              b3: [-1.25, 0.65],
              w3: [-3.2, 1.2],
              w4: [0.2, 4.4],
              b1: [-0.5, 4.8],
              b2: [-1.0, 3.6],
              w1: [-48.0, -12.0],
              w2: [-6.5, 1.5]
            };
            const base = windows[paramKey] || [curVal - 2, curVal + 2];
            return [Math.min(base[0], curVal - 0.3), Math.max(base[1], curVal + 0.3)];
          }

          _setupInteraction() {
            const getPos = (e) => {
              const r = this.canvas.getBoundingClientRect();
              return { x: e.clientX - r.left, y: e.clientY - r.top };
            };

            const scrub1D = (px) => {
              if (!this.lastState) return;
              const { selectedParam = 'b3', params } = this.lastState;
              const [pMin, pMax] = this._getParamWindow(selectedParam, params[selectedParam]);
              const padL = 52;
              const padR = 22;
              const t = clamp((px - padL) / Math.max(40, this.width - padL - padR), 0, 1);
              const val = pMin + t * (pMax - pMin);
              this.callbacks.onScrubParam?.(selectedParam, val);
            };

            this.canvas.addEventListener('pointerdown', (e) => {
              if (!this.lastState) return;
              this.isDragging = true;
              this.lastPos = getPos(e);
              this.canvas.setPointerCapture(e.pointerId);
              if (this.lastState.viewMode !== 'surface3d') {
                scrub1D(this.lastPos.x);
              }
            });

            this.canvas.addEventListener('pointermove', (e) => {
              if (!this.isDragging || !this.lastState) return;
              const pos = getPos(e);
              if (this.lastState.viewMode === 'surface3d') {
                this.azimuth += (pos.x - this.lastPos.x) * 0.009;
                this.elevation = clamp(this.elevation + (pos.y - this.lastPos.y) * 0.008, 0.2, 1.3);
              } else {
                scrub1D(pos.x);
              }
              this.lastPos = pos;
            });

            this.canvas.addEventListener('pointerup', () => {
              this.isDragging = false;
            });
          }

          render(state) {
            this.lastState = state;
            if (state.viewMode === 'surface3d') {
              this._renderSurface3D(state);
            } else {
              this._renderCurve1D(state);
            }
          }

          _renderCurve1D(state) {
            const ctx = this.ctx;
            const { points, params, actType = 'softplus', selectedParam = 'b3', evalStats, stepHistory = [] } = state;

            ctx.save();
            ctx.scale(this.dpr, this.dpr);
            ctx.fillStyle = '#030407';
            ctx.fillRect(0, 0, this.width, this.height);

            const pad = { l: 52, r: 22, t: 28, b: 40 };
            const pw = Math.max(40, this.width - pad.l - pad.r);
            const ph = Math.max(40, this.height - pad.t - pad.b);

            const curVal = params[selectedParam];
            const [pMin, pMax] = this._getParamWindow(selectedParam, curVal);

            const samples = 64;
            const curve = [];
            let maxSSR = Math.max(3.8, evalStats.ssr * 1.25);
            for (let i = 0; i <= samples; i++) {
              const pv = pMin + (i / samples) * (pMax - pMin);
              const testP = { ...params, [selectedParam]: pv };
              const ssr = computeSSRFast(points, testP, actType);
              if (ssr > maxSSR) maxSSR = ssr;
              curve.push({ pv, ssr });
            }

            const toX = (pv) => pad.l + ((pv - pMin) / (pMax - pMin)) * pw;
            const toY = (ssr) => pad.t + ph - (Math.min(maxSSR, Math.max(0, ssr)) / maxSSR) * ph;

            // Axes
            ctx.strokeStyle = 'rgba(203, 213, 225, 0.38)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(pad.l, pad.t);
            ctx.lineTo(pad.l, pad.t + ph);
            ctx.lineTo(pad.l + pw, pad.t + ph);
            ctx.stroke();

            // Ticks
            ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
            ctx.font = '500 10.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
            ctx.textAlign = 'center';
            for (let k = 0; k <= 4; k++) {
              const tv = pMin + (k / 4) * (pMax - pMin);
              ctx.fillText(tv.toFixed(2), toX(tv), pad.t + ph + 14);
            }

            const paramNames = {
              b3: 'Final Bias (b₃)',
              w3: 'Top Out Weight (w₃)',
              w4: 'Bottom Out Weight (w₄)',
              w1: 'Top Input Weight (w₁)',
              b1: 'Top Hidden Bias (b₁)',
              w2: 'Bottom Input Weight (w₂)',
              b2: 'Bottom Hidden Bias (b₂)'
            };
            ctx.fillStyle = '#f9a8d4';
            ctx.font = '600 11.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
            ctx.fillText(paramNames[selectedParam] || selectedParam, pad.l + pw * 0.5, this.height - 6);

            ctx.textAlign = 'right';
            ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
            ctx.font = '500 10.5px "SF Mono", Menlo, monospace';
            ctx.fillText('0', pad.l - 7, toY(0) + 3);
            ctx.fillText((maxSSR * 0.5).toFixed(1), pad.l - 7, toY(maxSSR * 0.5) + 3);
            ctx.fillText(maxSSR.toFixed(1), pad.l - 7, toY(maxSSR) + 3);

            // Clip curve & tangent
            ctx.save();
            ctx.beginPath();
            ctx.rect(pad.l, pad.t - 6, pw, ph + 8);
            ctx.clip();

            // Pink SSR Loss Curve (matching textbook pages 258-268!)
            ctx.strokeStyle = 'rgba(236, 72, 153, 0.25)';
            ctx.lineWidth = 8;
            ctx.beginPath();
            curve.forEach((c, i) => (i === 0 ? ctx.moveTo(toX(c.pv), toY(c.ssr)) : ctx.lineTo(toX(c.pv), toY(c.ssr))));
            ctx.stroke();

            ctx.strokeStyle = '#ec4899';
            ctx.lineWidth = 2.8;
            ctx.beginPath();
            curve.forEach((c, i) => (i === 0 ? ctx.moveTo(toX(c.pv), toY(c.ssr)) : ctx.lineTo(toX(c.pv), toY(c.ssr))));
            ctx.stroke();

            // Historical step dots along curve
            for (let i = 0; i < stepHistory.length - 1; i++) {
              const st = stepHistory[i];
              const sv = st.params[selectedParam];
              ctx.fillStyle = 'rgba(52, 211, 153, 0.72)';
              ctx.strokeStyle = '#ffffff';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.arc(toX(sv), toY(st.ssr), 4.2, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
            }

            // Blue Chain-Rule Tangent Line (matching textbook pages 259-267!)
            const grad = evalStats.grads[selectedParam] ?? 0;
            const span = (pMax - pMin) * 0.22;
            const tx0 = toX(curVal - span);
            const ty0 = toY(evalStats.ssr - grad * span);
            const tx1 = toX(curVal + span);
            const ty1 = toY(evalStats.ssr + grad * span);

            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.moveTo(tx0, ty0);
            ctx.lineTo(tx1, ty1);
            ctx.stroke();

            // Current glowing dot on Pink SSR Curve
            const cx = toX(curVal);
            const cy = toY(evalStats.ssr);
            const glow = ctx.createRadialGradient(cx, cy, 1, cx, cy, 16);
            glow.addColorStop(0, '#ffffff');
            glow.addColorStop(0.4, 'rgba(244, 114, 182, 0.85)');
            glow.addColorStop(1, 'rgba(244, 114, 182, 0)');
            ctx.fillStyle = glow;
            ctx.beginPath();
            ctx.arc(cx, cy, 16, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = '#ffffff';
            ctx.strokeStyle = '#ec4899';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(cx, cy, 5.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            ctx.restore();

            // Header formula readout
            ctx.fillStyle = '#e2e8f0';
            ctx.font = '600 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
            ctx.textAlign = 'left';
            ctx.fillText(
              `SSR = ${evalStats.ssr.toFixed(3)}  |  Slope d(SSR)/d(${selectedParam}) = ${grad >= 0 ? '+' : ''}${grad.toFixed(2)}`,
              pad.l,
              17
            );

            ctx.restore();
          }

          _renderSurface3D(state) {
            const ctx = this.ctx;
            const { points, params, actType = 'softplus', evalStats, stepHistory = [] } = state;
            const w = this.width;
            const h = this.height;

            ctx.save();
            ctx.scale(this.dpr, this.dpr);
            ctx.fillStyle = '#030407';
            ctx.fillRect(0, 0, w, h);

            // Plot 3D surface over (w3 in [-2.6, 0.4], b3 in [-1.4, 0.6])
            const w3Center = -1.30;
            const w3Rad = 1.5;
            const b3Center = -0.58;
            const b3Rad = 1.0;
            const N = 22;

            const proj = (nx, ny, nz) => {
              const cA = Math.cos(this.azimuth);
              const sA = Math.sin(this.azimuth);
              const cE = Math.cos(this.elevation);
              const sE = Math.sin(this.elevation);
              const zc = nz - 0.48;
              const rx = nx * cA - ny * sA;
              const ry = nx * sA + ny * cA;
              const cy = zc * cE - ry * sE;
              const cz = ry * cE + zc * sE;
              const sc = Math.min(w, h) * 0.34 * (4 / Math.max(1.3, 4 + cz * 0.55));
              return { sx: w * 0.5 + rx * sc, sy: h * 0.57 - cy * sc, d: cz };
            };

            const grid = [];
            let maxS = 2.5;
            for (let i = 0; i <= N; i++) {
              grid[i] = [];
              const u = (i / N - 0.5) * 2;
              const pw3 = w3Center + u * w3Rad;
              for (let j = 0; j <= N; j++) {
                const v = (j / N - 0.5) * 2;
                const pb3 = b3Center + v * b3Rad;
                const ssr = computeSSRFast(points, { ...params, w3: pw3, b3: pb3 }, actType);
                if (ssr > maxS) maxS = ssr;
                grid[i][j] = { u, v, ssr };
              }
            }

            const pg = [];
            for (let i = 0; i <= N; i++) {
              pg[i] = [];
              for (let j = 0; j <= N; j++) {
                const cell = grid[i][j];
                const nz = (cell.ssr / maxS) * 1.28;
                pg[i][j] = { ...proj(cell.u, cell.v, nz), nz };
              }
            }

            const quads = [];
            for (let i = 0; i < N; i++) {
              for (let j = 0; j < N; j++) {
                quads.push({
                  p0: pg[i][j],
                  p1: pg[i + 1][j],
                  p2: pg[i + 1][j + 1],
                  p3: pg[i][j + 1],
                  d: (pg[i][j].d + pg[i + 1][j + 1].d) * 0.5,
                  nz: pg[i][j].nz
                });
              }
            }
            quads.sort((a, b) => b.d - a.d);

            for (const q of quads) {
              const hn = Math.min(1, q.nz / 1.25);
              ctx.fillStyle = `rgba(${Math.round(45 + 115 * hn)}, ${Math.round(55 + 45 * (1 - hn))}, ${Math.round(135 + 65 * (1 - hn * 0.4))}, 0.78)`;
              ctx.strokeStyle = 'rgba(244, 114, 182, 0.22)';
              ctx.lineWidth = 0.65;
              ctx.beginPath();
              ctx.moveTo(q.p0.sx, q.p0.sy);
              ctx.lineTo(q.p1.sx, q.p1.sy);
              ctx.lineTo(q.p2.sx, q.p2.sy);
              ctx.lineTo(q.p3.sx, q.p3.sy);
              ctx.closePath();
              ctx.fill();
              ctx.stroke();
            }

            // Trail
            if (stepHistory.length > 1) {
              ctx.strokeStyle = '#34d399';
              ctx.lineWidth = 2.2;
              ctx.beginPath();
              stepHistory.forEach((st, idx) => {
                const u = clamp((st.params.w3 - w3Center) / w3Rad, -1.1, 1.1);
                const v = clamp((st.params.b3 - b3Center) / b3Rad, -1.1, 1.1);
                const nz = Math.min(1.4, (st.ssr / maxS) * 1.28) + 0.025;
                const p = proj(u, v, nz);
                if (idx === 0) ctx.moveTo(p.sx, p.sy);
                else ctx.lineTo(p.sx, p.sy);
              });
              ctx.stroke();
            }

            // Current orb
            const cu = clamp((params.w3 - w3Center) / w3Rad, -1.1, 1.1);
            const cv = clamp((params.b3 - b3Center) / b3Rad, -1.1, 1.1);
            const cnz = Math.min(1.4, (evalStats.ssr / maxS) * 1.28) + 0.03;
            const cp = proj(cu, cv, cnz);
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(cp.sx, cp.sy, 5.2, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = 'rgba(226, 232, 240, 0.8)';
            ctx.font = '500 10.5px "SF Mono", Menlo, monospace';
            ctx.fillText('3D NN Loss Surface SSR(w₃, b₃) · Drag to orbit', 12, 16);

            ctx.restore();
          }
        }

        function clamp(v, lo, hi) {
          return Math.max(lo, Math.min(hi, v));
        }
