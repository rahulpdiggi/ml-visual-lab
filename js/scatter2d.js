// High-DPI 2D Manim-inspired Canvas Renderer for Data, Regression Line, Residuals, Error Squares & Anatomy

import { getCanvasPalette } from './theme.js';

export class Scatter2DRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 800;
    this.height = 540;
    this.padding = { top: 38, right: 38, bottom: 62, left: 72 };

    this.hoveredPointIndex = -1;
    this.draggingPointIndex = -1;
    this.draggingLineMode = null; // 'intercept' | 'slope' | null
    this.pointerPos = null;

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

    // Responsive padding
    const compact = this.width < 520;
    this.padding = {
      top: compact ? 28 : 38,
      right: compact ? 22 : 38,
      bottom: compact ? 50 : 60,
      left: compact ? 54 : 68
    };
  }

  getPlotRect() {
    return {
      x: this.padding.left,
      y: this.padding.top,
      w: Math.max(50, this.width - this.padding.left - this.padding.right),
      h: Math.max(50, this.height - this.padding.top - this.padding.bottom)
    };
  }

  toScreenX(x, xDomain) {
    const plot = this.getPlotRect();
    return plot.x + ((x - xDomain[0]) / (xDomain[1] - xDomain[0])) * plot.w;
  }

  toScreenY(y, yDomain) {
    const plot = this.getPlotRect();
    return plot.y + plot.h - ((y - yDomain[0]) / (yDomain[1] - yDomain[0])) * plot.h;
  }

  toDataX(px, xDomain) {
    const plot = this.getPlotRect();
    const t = (px - plot.x) / plot.w;
    return xDomain[0] + t * (xDomain[1] - xDomain[0]);
  }

  toDataY(py, yDomain) {
    const plot = this.getPlotRect();
    const t = (plot.y + plot.h - py) / plot.h;
    return yDomain[0] + t * (yDomain[1] - yDomain[0]);
  }

  _setupInteraction() {
    const getLocalPos = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
      };
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.lastState) return;
      const pos = getLocalPos(e);
      this.pointerPos = pos;
      const { points, xDomain, yDomain, m, b, allowPointEdit, allowLineDrag, lineAlpha, predictAlpha } = this.lastState;

      // 1. Check if clicking near an existing point
      const hitIdx = this._findNearestPoint(pos.x, pos.y, points, xDomain, yDomain, 16);
      if (hitIdx !== -1 && allowPointEdit) {
        if (e.altKey || this.lastState.pointTool === 'delete') {
          if (this.callbacks.onDeletePoint) this.callbacks.onDeletePoint(hitIdx);
          return;
        }
        this.draggingPointIndex = hitIdx;
        this.canvas.setPointerCapture(e.pointerId);
        return;
      }

      // 2. If in Predict interactive mode and clicking inside plot, update predictX
      const plot = this.getPlotRect();
      const insidePlot =
        pos.x >= plot.x && pos.x <= plot.x + plot.w && pos.y >= plot.y && pos.y <= plot.y + plot.h;

      if (allowPointEdit && this.lastState.pointTool === 'add' && insidePlot && hitIdx === -1) {
        const dx = Math.max(xDomain[0] + 0.1, Math.min(xDomain[1] - 0.1, this.toDataX(pos.x, xDomain)));
        const dy = Math.max(yDomain[0] + 1, Math.min(yDomain[1] - 1, this.toDataY(pos.y, yDomain)));
        if (this.callbacks.onAddPoint) this.callbacks.onAddPoint({ x: Number(dx.toFixed(2)), y: Number(dy.toFixed(1)) });
        return;
      }

      // 3. Check if grabbing the regression line directly!
      if (allowLineDrag && lineAlpha > 0.4 && insidePlot) {
        const dataX = this.toDataX(pos.x, xDomain);
        const lineScreenY = this.toScreenY(m * dataX + b, yDomain);
        if (Math.abs(pos.y - lineScreenY) < 16) {
          this.draggingLineMode = dataX < (xDomain[0] + (xDomain[1] - xDomain[0]) * 0.24) ? 'intercept' : 'slope';
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
      }

      // 4. If prediction ray is active, clicking updates prediction X
      if (predictAlpha > 0.5 && insidePlot && this.callbacks.onPredictXChange) {
        const dataX = Math.max(xDomain[0], Math.min(xDomain[1], this.toDataX(pos.x, xDomain)));
        this.callbacks.onPredictXChange(dataX);
        this.draggingLineMode = 'predict';
        this.canvas.setPointerCapture(e.pointerId);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.lastState) return;
      const pos = getLocalPos(e);
      this.pointerPos = pos;
      const { points, xDomain, yDomain, m, b, allowPointEdit, allowLineDrag, lineAlpha } = this.lastState;

      if (this.draggingPointIndex !== -1) {
        const dx = Math.max(xDomain[0] + 0.1, Math.min(xDomain[1] - 0.1, this.toDataX(pos.x, xDomain)));
        const dy = Math.max(yDomain[0] + 1, Math.min(yDomain[1] - 1, this.toDataY(pos.y, yDomain)));
        if (this.callbacks.onMovePoint) {
          this.callbacks.onMovePoint(this.draggingPointIndex, {
            x: Number(dx.toFixed(2)),
            y: Number(dy.toFixed(1))
          });
        }
        this.canvas.style.cursor = 'grabbing';
        return;
      }

      if (this.draggingLineMode === 'intercept') {
        const dataX = this.toDataX(pos.x, xDomain);
        const targetY = this.toDataY(pos.y, yDomain);
        const newB = Math.max(0, Math.min(110, targetY - m * dataX));
        if (this.callbacks.onDirectLineChange) {
          this.callbacks.onDirectLineChange(m, newB);
        }
        this.canvas.style.cursor = 'ns-resize';
        return;
      }

      if (this.draggingLineMode === 'slope') {
        const dataX = Math.max(0.8, this.toDataX(pos.x, xDomain));
        const targetY = this.toDataY(pos.y, yDomain);
        const newM = Math.max(-6, Math.min(15, (targetY - b) / dataX));
        if (this.callbacks.onDirectLineChange) {
          this.callbacks.onDirectLineChange(newM, b);
        }
        this.canvas.style.cursor = 'grabbing';
        return;
      }

      if (this.draggingLineMode === 'predict') {
        const dataX = Math.max(xDomain[0], Math.min(xDomain[1], this.toDataX(pos.x, xDomain)));
        if (this.callbacks.onPredictXChange) this.callbacks.onPredictXChange(dataX);
        this.canvas.style.cursor = 'ew-resize';
        return;
      }

      // Hover detection
      const prevHover = this.hoveredPointIndex;
      this.hoveredPointIndex = this._findNearestPoint(pos.x, pos.y, points, xDomain, yDomain, 16);
      if (prevHover !== this.hoveredPointIndex && this.callbacks.onHoverPoint) {
        this.callbacks.onHoverPoint(this.hoveredPointIndex);
      }

      if (this.hoveredPointIndex !== -1) {
        this.canvas.style.cursor = allowPointEdit ? 'grab' : 'pointer';
      } else if (allowLineDrag && lineAlpha > 0.4) {
        const dataX = this.toDataX(pos.x, xDomain);
        const lineScreenY = this.toScreenY(m * dataX + b, yDomain);
        if (
          dataX >= xDomain[0] &&
          dataX <= xDomain[1] &&
          Math.abs(pos.y - lineScreenY) < 14
        ) {
          this.canvas.style.cursor = 'grab';
        } else {
          this.canvas.style.cursor = allowPointEdit && this.lastState.pointTool === 'add' ? 'crosshair' : 'default';
        }
      } else {
        this.canvas.style.cursor = 'default';
      }
    });

    const endDrag = () => {
      this.draggingPointIndex = -1;
      this.draggingLineMode = null;
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('pointerleave', () => {
      if (this.draggingPointIndex === -1 && !this.draggingLineMode) {
        this.hoveredPointIndex = -1;
        this.pointerPos = null;
        if (this.callbacks.onHoverPoint) this.callbacks.onHoverPoint(-1);
      }
    });
  }

  _findNearestPoint(px, py, points, xDomain, yDomain, maxDist) {
    let bestIdx = -1;
    let bestD2 = maxDist * maxDist;
    for (let i = 0; i < points.length; i++) {
      const sx = this.toScreenX(points[i].x, xDomain);
      const sy = this.toScreenY(points[i].y, yDomain);
      const d2 = (px - sx) ** 2 + (py - sy) ** 2;
      if (d2 <= bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  /**
   * Main render entry point called at 60fps.
   */
  render(state) {
    this.lastState = state;
    const ctx = this.ctx;
    const {
      dataset,
      points,
      m,
      b,
      ols,
      evalStats,
      xDomain,
      yDomain,
      lineAlpha = 1,
      residualAlpha = 0,
      squareAlpha = 0,
      anatomyAlpha = 0,
      optimalGhostAlpha = 0,
      predictAlpha = 0,
      predictX = 6.5,
      highlightSignedPair = false,
      showAllSquareFill = true,
      trailLines = [],
      time = 0
    } = state;

    const pal = getCanvasPalette();

    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // Canvas background (Deep obsidian in Dark Mode, crisp drafting paper in Light Mode)
    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    // Subtle atmospheric radial vignette behind plot center
    const plot = this.getPlotRect();
    const bgGlow = ctx.createRadialGradient(
      plot.x + plot.w * 0.52,
      plot.y + plot.h * 0.48,
      20,
      plot.x + plot.w * 0.52,
      plot.y + plot.h * 0.48,
      Math.max(plot.w, plot.h) * 0.72
    );
    bgGlow.addColorStop(0, pal.vignetteInner);
    bgGlow.addColorStop(1, pal.vignetteOuter);
    ctx.fillStyle = bgGlow;
    ctx.fillRect(0, 0, this.width, this.height);

    // 1. Subtle coordinate grid & crisp axes
    this._drawAxes(ctx, dataset, xDomain, yDomain, plot, pal);

    // Clip inner geometric elements cleanly to expanded plot region
    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x - 16, plot.y - 18, plot.w + 34, plot.h + 26);
    ctx.clip();

    // 2. Optional Optimal OLS Reference Ghost Line
    if (optimalGhostAlpha > 0.01 && points.length >= 2) {
      this._drawLine(ctx, ols.m, ols.b, xDomain, yDomain, {
        alpha: optimalGhostAlpha * 0.45,
        color: '#f5b65b',
        glowColor: 'rgba(245, 182, 91, 0.12)',
        dashed: true,
        width: 1.8
      });
    }

    // 3. Historical Gradient Descent Step Ghost Trail Lines
    if (trailLines && trailLines.length > 0 && lineAlpha > 0.05) {
      const count = trailLines.length;
      for (let i = 0; i < count; i++) {
        const tl = trailLines[i];
        const ageRatio = (i + 1) / (count + 1);
        this._drawLine(ctx, tl.m, tl.b, xDomain, yDomain, {
          alpha: lineAlpha * ageRatio * 0.24,
          color: '#60a5fa',
          glowColor: 'transparent',
          dashed: false,
          width: 1.4
        });
      }
    }

    // Identify featured showcase points (e.g. +10 and -10 in Chapters 3 & 4)
    const featuredIndices = this._getFeaturedIndices(evalStats.residuals, highlightSignedPair);

    // 4. Squared Error Geometric Boxes (Screenshot 3 style!)
    if (squareAlpha > 0.01 && lineAlpha > 0.05) {
      this._drawErrorSquares(
        ctx,
        evalStats.residuals,
        xDomain,
        yDomain,
        squareAlpha * lineAlpha,
        featuredIndices,
        showAllSquareFill
      );
    }

    // 5. Signed Error Residual Vertical Segments (Screenshot 2 style!)
    if (residualAlpha > 0.01 && lineAlpha > 0.05) {
      this._drawResiduals(
        ctx,
        evalStats.residuals,
        xDomain,
        yDomain,
        residualAlpha * lineAlpha,
        featuredIndices,
        highlightSignedPair && squareAlpha < 0.3
      );
    }

    // 6. Slope (m) & Intercept (b) Visual Anatomy (Rise/Run triangle & Y-intercept beacon)
    if (anatomyAlpha > 0.01 && lineAlpha > 0.05) {
      this._drawLineAnatomy(ctx, m, b, xDomain, yDomain, anatomyAlpha * lineAlpha, time);
    }

    // 7. Prediction Projection Ray (Chapter 1 / Chapter 8)
    if (predictAlpha > 0.01 && lineAlpha > 0.05) {
      this._drawPredictionRay(ctx, m, b, predictX, xDomain, yDomain, dataset, predictAlpha * lineAlpha, time);
    }

    // 8. Main Regression Line (smoothly shifts from Electric Blue -> Radiant Gold near OLS optimum!)
    if (lineAlpha > 0.01) {
      const optimality = this._computeOptimalityFactor(evalStats.mse, ols.mse);
      const lineColor = lerpColor(pal.lineExplore, pal.lineOptimum, optimality);
      const glowColor =
        optimality > 0.5
          ? `rgba(245, 182, 91, ${(0.18 + 0.22 * optimality).toFixed(3)})`
          : `rgba(46, 124, 246, 0.18)`;

      this._drawLine(ctx, m, b, xDomain, yDomain, {
        alpha: lineAlpha,
        color: lineColor,
        glowColor,
        dashed: false,
        width: 3.1 + optimality * 0.5
      });
    }

    ctx.restore(); // End clip

    // 9. Glowing Data Points
    this._drawDataPoints(ctx, points, xDomain, yDomain, featuredIndices, pal);

    // 10. Hovered Point Floating Inspector Tooltip
    if (this.hoveredPointIndex !== -1 && this.hoveredPointIndex < points.length) {
      this._drawHoverTooltip(
        ctx,
        points[this.hoveredPointIndex],
        evalStats.residuals[this.hoveredPointIndex],
        dataset,
        xDomain,
        yDomain,
        lineAlpha > 0.2,
        pal
      );
    }

    ctx.restore();
  }

  _computeOptimalityFactor(mse, minMse) {
    const excess = Math.max(0, mse - minMse);
    // Smooth transition: when excess MSE < 35, starts warming toward gold; at excess < 1.5, pure gold!
    return Math.exp(-excess / 18);
  }

  _getFeaturedIndices(residuals, highlightSignedPair) {
    const set = new Set();
    if (this.hoveredPointIndex !== -1) {
      set.add(this.hoveredPointIndex);
    }
    if (!highlightSignedPair || residuals.length < 2) return set;

    // Pick one prominent positive residual and one prominent negative residual (near +10 and -10 in Exam dataset!)
    let bestPosIdx = -1;
    let bestPosScore = -Infinity;
    let bestNegIdx = -1;
    let bestNegScore = -Infinity;

    for (let i = 0; i < residuals.length; i++) {
      const r = residuals[i];
      if (r.err > 1.5) {
        // Prefer central points with clear ~8-14 error so their squares fit beautifully inside the frame
        const centrality = 1 - Math.abs(r.x - 4.8) * 0.08;
        const score = Math.min(r.err, 14) * centrality;
        if (score > bestPosScore) {
          bestPosScore = score;
          bestPosIdx = i;
        }
      } else if (r.err < -1.5) {
        const centrality = 1 - Math.abs(r.x - 1.5) * 0.06;
        const score = Math.min(Math.abs(r.err), 14) * centrality;
        if (score > bestNegScore) {
          bestNegScore = score;
          bestNegIdx = i;
        }
      }
    }

    if (bestPosIdx !== -1) set.add(bestPosIdx);
    if (bestNegIdx !== -1) set.add(bestNegIdx);
    return set;
  }

    _drawAxes(ctx, dataset, xDomain, yDomain, plot, pal) {
      ctx.save();

      // Faint interior grid lines
      ctx.strokeStyle = pal.gridStroke;
      ctx.lineWidth = 1;
      for (const xt of dataset.xTicks) {
        if (xt === xDomain[0]) continue;
        const sx = this.toScreenX(xt, xDomain);
        ctx.beginPath();
        ctx.moveTo(sx, plot.y);
        ctx.lineTo(sx, plot.y + plot.h);
        ctx.stroke();
      }
      for (const yt of dataset.yTicks) {
        const sy = this.toScreenY(yt, yDomain);
        ctx.beginPath();
        ctx.moveTo(plot.x, sy);
        ctx.lineTo(plot.x + plot.w, sy);
        ctx.stroke();
      }

      // Main L-axes
      ctx.strokeStyle = pal.axisStroke;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      // Y-axis
      ctx.moveTo(plot.x, plot.y - 6);
      ctx.lineTo(plot.x, plot.y + plot.h + 6);
      // X-axis
      ctx.moveTo(plot.x - 4, plot.y + plot.h);
      ctx.lineTo(plot.x + plot.w + 8, plot.y + plot.h);
      ctx.stroke();

      // X ticks & numbers
      ctx.fillStyle = pal.tickText;
      ctx.font = '500 12px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';

      for (const xt of dataset.xTicks) {
        const sx = this.toScreenX(xt, xDomain);
        ctx.strokeStyle = pal.axisStroke;
        ctx.beginPath();
        ctx.moveTo(sx, plot.y + plot.h - 4);
        ctx.lineTo(sx, plot.y + plot.h + 4);
        ctx.stroke();
        ctx.fillText(String(xt), sx, plot.y + plot.h + 10);
      }

      // Y ticks & numbers
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const yt of dataset.yTicks) {
        const sy = this.toScreenY(yt, yDomain);
        ctx.strokeStyle = pal.axisStroke;
        ctx.beginPath();
        ctx.moveTo(plot.x - 4, sy);
        ctx.lineTo(plot.x + 5, sy);
        ctx.stroke();
        ctx.fillText(String(yt), plot.x - 10, sy);
      }

      // Axis Titles
      ctx.fillStyle = pal.axisTitle;
      ctx.font = '500 15px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(dataset.xLabel, plot.x + plot.w * 0.5, this.height - 10);

      ctx.save();
      ctx.translate(18, plot.y + plot.h * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(dataset.yLabel, 0, 0);
      ctx.restore();

      ctx.restore();
    }

    _drawLine(ctx, m, b, xDomain, yDomain, opts) {
      const x0 = xDomain[0] - 0.15;
      const x1 = xDomain[1] + 0.25;
      const sx0 = this.toScreenX(x0, xDomain);
      const sy0 = this.toScreenY(m * x0 + b, yDomain);
      const sx1 = this.toScreenX(x1, xDomain);
      const sy1 = this.toScreenY(m * x1 + b, yDomain);

      ctx.save();
      ctx.globalAlpha = opts.alpha;
      ctx.lineCap = 'round';

      if (opts.dashed) {
        ctx.setLineDash([6, 6]);
      }

      // Soft outer glow stroke (Manim golden/blue bloom)
      if (opts.glowColor && opts.glowColor !== 'transparent') {
        ctx.strokeStyle = opts.glowColor;
        ctx.lineWidth = opts.width * 4.2;
        ctx.beginPath();
        ctx.moveTo(sx0, sy0);
        ctx.lineTo(sx1, sy1);
        ctx.stroke();

        ctx.lineWidth = opts.width * 2.1;
        ctx.beginPath();
        ctx.moveTo(sx0, sy0);
        ctx.lineTo(sx1, sy1);
        ctx.stroke();
      }

      // Crisp core stroke
      ctx.strokeStyle = opts.color;
      ctx.lineWidth = opts.width;
      ctx.beginPath();
      ctx.moveTo(sx0, sy0);
      ctx.lineTo(sx1, sy1);
      ctx.stroke();

      ctx.restore();
    }

    _drawResiduals(ctx, residuals, xDomain, yDomain, alpha, featuredIndices, showBadges) {
      ctx.save();
      for (let i = 0; i < residuals.length; i++) {
        const r = residuals[i];
        const sx = this.toScreenX(r.x, xDomain);
        const syPoint = this.toScreenY(r.y, yDomain);
        const syHat = this.toScreenY(r.yHat, yDomain);
        // Animate residual length growing smoothly from point to line
        const syEnd = syPoint + (syHat - syPoint) * Math.min(1, alpha * 1.15);

        const isPos = r.err >= 0;
        const isFeatured = featuredIndices.has(i);
        const baseColor = isPos ? '245, 166, 56' : '107, 163, 255';

        ctx.strokeStyle = `rgba(${baseColor}, ${((isFeatured ? 0.95 : 0.42) * alpha).toFixed(3)})`;
        ctx.lineWidth = isFeatured ? 2.4 : 1.25;
        ctx.beginPath();
        ctx.moveTo(sx, syPoint);
        ctx.lineTo(sx, syEnd);
        ctx.stroke();

        if (showBadges && isFeatured && Math.abs(r.err) > 0.6) {
          const midY = (syPoint + syHat) * 0.5;
          const signStr = r.err >= 0 ? `+${r.err.toFixed(1)}` : `−${Math.abs(r.err).toFixed(1)}`;
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.font = '600 13px "SF Mono", "JetBrains Mono", Menlo, monospace';
          const textW = ctx.measureText(signStr).width;
          const offsetX = isPos ? -textW - 14 : 10;
          ctx.fillStyle = 'rgba(8, 11, 18, 0.85)';
          roundRect(ctx, sx + offsetX - 5, midY - 11, textW + 10, 22, 5);
          ctx.fill();
          ctx.strokeStyle = `rgba(${baseColor}, 0.55)`;
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.fillStyle = isPos ? '#fbbf24' : '#7dd3fc';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(signStr, sx + offsetX, midY);
          ctx.restore();
        }
      }
      ctx.restore();
    }

    _drawErrorSquares(ctx, residuals, xDomain, yDomain, alpha, featuredIndices, showAllFill) {
      ctx.save();
      for (let i = 0; i < residuals.length; i++) {
        const r = residuals[i];
        const isFeatured = featuredIndices.has(i);
        if (!showAllFill && !isFeatured) continue;

        const sx = this.toScreenX(r.x, xDomain);
        const syPoint = this.toScreenY(r.y, yDomain);
        const syHat = this.toScreenY(r.yHat, yDomain);
        const side = Math.abs(syHat - syPoint) * alpha;
        if (side < 1.5) continue;

        const isPos = r.err >= 0;
        const rgb = isPos ? '245, 166, 56' : '96, 165, 250';
        const topY = Math.min(syPoint, syHat);
        // Extend square to the right cleanly (like Screenshot 3!), flipping left only near right edge
        const plot = this.getPlotRect();
        const dir = sx + side > plot.x + plot.w + 8 ? -1 : 1;
        const leftX = dir === 1 ? sx : sx - side;

        const fillOpacity = isFeatured ? 0.28 : 0.085;
        const strokeOpacity = isFeatured ? 0.82 : 0.24;

        ctx.fillStyle = `rgba(${rgb}, ${(fillOpacity * alpha).toFixed(3)})`;
        ctx.fillRect(leftX, topY, side, side);

        ctx.strokeStyle = `rgba(${rgb}, ${(strokeOpacity * alpha).toFixed(3)})`;
        ctx.lineWidth = isFeatured ? 1.6 : 0.9;
        ctx.strokeRect(leftX, topY, side, side);

        // Show live squared area inside featured squares when roomy enough
        if (isFeatured && side > 34 && alpha > 0.65) {
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.fillStyle = isPos ? '#fde68a' : '#bae6fd';
          ctx.font = '600 11.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${r.sq.toFixed(0)}`, leftX + side * 0.5, topY + side * 0.5);
          ctx.restore();
        }
      }
      ctx.restore();
    }

    _drawLineAnatomy(ctx, m, b, xDomain, yDomain, alpha, time) {
      ctx.save();
      ctx.globalAlpha = alpha;

      // 1. Intercept (b) glowing magenta marker at x = 0
      const sx0 = this.toScreenX(0, xDomain);
      const syB = this.toScreenY(b, yDomain);
      const pulse = 1 + 0.16 * Math.sin(time * 3.2);

      const bGlow = ctx.createRadialGradient(sx0, syB, 2, sx0, syB, 20 * pulse);
      bGlow.addColorStop(0, 'rgba(236, 72, 153, 0.75)');
      bGlow.addColorStop(1, 'rgba(236, 72, 153, 0)');
      ctx.fillStyle = bGlow;
      ctx.beginPath();
      ctx.arc(sx0, syB, 20 * pulse, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#f472b6';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx0, syB, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Intercept badge
      const bLabel = `b = ${b.toFixed(1)}`;
      ctx.font = '600 12px "SF Mono", "JetBrains Mono", Menlo, monospace';
      const bw = ctx.measureText(bLabel).width + 14;
      ctx.fillStyle = 'rgba(24, 10, 24, 0.9)';
      roundRect(ctx, sx0 + 12, syB - 13, bw, 24, 6);
      ctx.fill();
      ctx.strokeStyle = 'rgba(236, 72, 153, 0.7)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = '#f9a8d4';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(bLabel, sx0 + 19, syB - 1);

      // 2. Slope (m = Rise / Run) right triangle from x = 3.0 to x = 4.5 (or 1 unit step: x = 3 to 4)
      const xStart = Math.max(xDomain[0] + 1.8, (xDomain[0] + xDomain[1]) * 0.34);
      const xEnd = xStart + 1.0; // Exact 1-unit run so Δy literally equals m!
      const yStart = m * xStart + b;
      const yEnd = m * xEnd + b;

      const px1 = this.toScreenX(xStart, xDomain);
      const py1 = this.toScreenY(yStart, yDomain);
      const px2 = this.toScreenX(xEnd, xDomain);
      const py2 = this.toScreenY(yEnd, yDomain);

      // Subtle shaded triangle interior
      ctx.fillStyle = 'rgba(139, 124, 248, 0.14)';
      ctx.beginPath();
      ctx.moveTo(px1, py1);
      ctx.lineTo(px2, py1);
      ctx.lineTo(px2, py2);
      ctx.closePath();
      ctx.fill();

      // Horizontal Run segment (Δx = 1)
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.85)';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px1, py1);
      ctx.lineTo(px2, py1);
      ctx.stroke();

      // Vertical Rise segment (Δy = m)
      ctx.setLineDash([]);
      ctx.strokeStyle = '#a78bfa';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(px2, py1);
      ctx.lineTo(px2, py2);
      ctx.stroke();

      // Labels for Run and Rise
      ctx.fillStyle = getCanvasPalette().isLight ? '#6d28d9' : '#ddd6fe';
      ctx.font = '600 11.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = m >= 0 ? 'top' : 'bottom';
      ctx.fillText('Δx = +1', (px1 + px2) * 0.5, py1 + (m >= 0 ? 6 : -6));

      const mText = `Δy = m = ${m >= 0 ? '+' : ''}${m.toFixed(2)}`;
      const mw = ctx.measureText(mText).width + 14;
      const midRiseY = (py1 + py2) * 0.5;
      ctx.fillStyle = 'rgba(17, 14, 34, 0.9)';
      roundRect(ctx, px2 + 10, midRiseY - 12, mw, 24, 6);
      ctx.fill();
      ctx.strokeStyle = 'rgba(139, 124, 248, 0.7)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = '#c4b5fd';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(mText, px2 + 17, midRiseY);

      ctx.restore();
    }

    _drawPredictionRay(ctx, m, b, predictX, xDomain, yDomain, dataset, alpha, time) {
      const plot = this.getPlotRect();
      const yHat = m * predictX + b;
      const sx = this.toScreenX(predictX, xDomain);
      const sy = this.toScreenY(yHat, yDomain);
      const axisY = plot.y + plot.h;

      ctx.save();
      ctx.globalAlpha = alpha;

      // Vertical ray from x-axis to line
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(sx, axisY);
      ctx.lineTo(sx, sy);
      // Horizontal ray from line to y-axis
      ctx.lineTo(plot.x, sy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Glowing target ring on the prediction point
      const pulse = 1 + 0.15 * Math.sin(time * 4);
      const ring = ctx.createRadialGradient(sx, sy, 2, sx, sy, 18 * pulse);
      ring.addColorStop(0, 'rgba(56, 189, 248, 0.85)');
      ring.addColorStop(1, 'rgba(56, 189, 248, 0)');
      ctx.fillStyle = ring;
      ctx.beginPath();
      ctx.arc(sx, sy, 18 * pulse, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#38bdf8';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Prediction callout pill
      const label = `x = ${predictX.toFixed(1)} ${dataset.xUnit} → ŷ = ${yHat.toFixed(1)} ${dataset.yUnit}`;
      ctx.font = '600 12px "SF Mono", "JetBrains Mono", Menlo, monospace';
      const tw = ctx.measureText(label).width + 18;
      const pillX = Math.min(plot.x + plot.w - tw - 4, Math.max(plot.x + 8, sx - tw * 0.5));
      const pillY = Math.max(plot.y + 8, sy - 38);

      ctx.fillStyle = 'rgba(8, 20, 34, 0.92)';
      roundRect(ctx, pillX, pillY, tw, 26, 7);
      ctx.fill();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = '#e0f2fe';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, pillX + 9, pillY + 13);

      ctx.restore();
    }

      _drawDataPoints(ctx, points, xDomain, yDomain, featuredIndices, pal) {
        ctx.save();
        for (let i = 0; i < points.length; i++) {
          const p = points[i];
          const sx = this.toScreenX(p.x, xDomain);
          const sy = this.toScreenY(p.y, yDomain);
          const isHovered = i === this.hoveredPointIndex;
          const isFeatured = featuredIndices.has(i);

          const haloRadius = isHovered ? 22 : isFeatured ? 18 : 15;
          const grad = ctx.createRadialGradient(sx, sy, 1.5, sx, sy, haloRadius);
            if (pal.isLight) {
              grad.addColorStop(0, isHovered ? 'rgba(99, 102, 241, 0.45)' : 'rgba(99, 102, 241, 0.28)');
              grad.addColorStop(1, 'rgba(99, 102, 241, 0)');
            } else if (isHovered) {
              grad.addColorStop(0, 'rgba(199, 210, 254, 0.85)');
              grad.addColorStop(0.35, 'rgba(129, 140, 248, 0.42)');
              grad.addColorStop(1, 'rgba(99, 102, 241, 0)');
            } else {
              grad.addColorStop(0, 'rgba(165, 180, 252, 0.55)');
              grad.addColorStop(0.38, 'rgba(99, 115, 215, 0.22)');
              grad.addColorStop(1, 'rgba(67, 78, 165, 0)');
            }

            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(sx, sy, haloRadius, 0, Math.PI * 2);
            ctx.fill();

            // Core dot
            ctx.fillStyle = pal.pointCore;
            ctx.beginPath();
            ctx.arc(sx, sy, isHovered ? 5.2 : 4.2, 0, Math.PI * 2);
            ctx.fill();
            if (pal.pointRing) {
              ctx.strokeStyle = pal.pointRing;
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
          }
          ctx.restore();
        }

          _drawHoverTooltip(ctx, point, residual, dataset, xDomain, yDomain, showModelStats, pal) {
            const sx = this.toScreenX(point.x, xDomain);
            const sy = this.toScreenY(point.y, yDomain);
            const lines = [`Actual: (${point.x.toFixed(2)} ${dataset.xUnit}, ${point.y.toFixed(1)} ${dataset.yUnit})`];
            if (showModelStats && residual) {
              const errSign = residual.err >= 0 ? '+' : '−';
              lines.push(`Predicted ŷ: ${residual.yHat.toFixed(1)}  |  Error: ${errSign}${Math.abs(residual.err).toFixed(1)}`);
              lines.push(`Squared Error e²: ${residual.sq.toFixed(1)}`);
            }

            ctx.save();
            ctx.font = '500 11.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
            let maxW = 0;
            for (const l of lines) {
              maxW = Math.max(maxW, ctx.measureText(l).width);
            }
            const boxW = maxW + 20;
            const boxH = lines.length * 18 + 12;

            let bx = sx + 14;
            let by = sy - boxH - 10;
            if (bx + boxW > this.width - 12) bx = sx - boxW - 14;
            if (by < 12) by = sy + 14;

            ctx.fillStyle = pal.tooltipBg;
            roundRect(ctx, bx, by, boxW, boxH, 8);
            ctx.fill();
            ctx.strokeStyle = pal.tooltipBorder;
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            for (let i = 0; i < lines.length; i++) {
              ctx.fillStyle = i === 0 ? pal.tooltipPrimary : i === 1 ? pal.tooltipSecondary : (pal.isLight ? '#b45309' : '#fbbf24');
              ctx.fillText(lines[i], bx + 10, by + 7 + i * 18);
            }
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

        function lerpColor(hexA, hexB, t) {
          const c1 = hexToRgb(hexA);
          const c2 = hexToRgb(hexB);
          const clamped = Math.max(0, Math.min(1, t));
          const r = Math.round(c1.r + (c2.r - c1.r) * clamped);
          const g = Math.round(c1.g + (c2.g - c1.g) * clamped);
          const b = Math.round(c1.b + (c2.b - c1.b) * clamped);
          return `rgb(${r}, ${g}, ${b})`;
        }

        function hexToRgb(hex) {
          const clean = hex.replace('#', '');
          const num = parseInt(clean, 16);
          return {
            r: (num >> 16) & 255,
            g: (num >> 8) & 255,
            b: num & 255
          };
        }
