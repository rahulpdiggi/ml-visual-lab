// Interactive 3D MSE Loss Surface, 2D Topographic Contour Map, and 1D Partial Derivative Slice Renderer

import { computeMSEFast } from './math.js';
import { getCanvasPalette } from './theme.js';

export class LossLandscapeRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 560;
    this.height = 460;

    // 3D Orbit Camera angles (calibrated to match Screenshot 4's dramatic perspective!)
    this.azimuth = -0.92;
    this.elevation = 0.56;
    this.targetAzimuth = -0.92;
    this.targetElevation = 0.56;
    this.zoom = 1.0;

    this.isDragging = false;
    this.dragMoved = false;
    this.dragStart = { x: 0, y: 0 };
    this.lastPointer = { x: 0, y: 0 };

    // Cached mesh data
    this.gridN = 30;
    this.meshCacheKey = '';
    this.meshVertices = [];
    this.projectedVertices = [];
    this.contourOffscreen = null;
    this.contourCacheKey = '';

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
    this.contourCacheKey = ''; // Invalidate offscreen contour bitmap on resize
  }

  setCameraPreset(azimuth, elevation) {
    this.targetAzimuth = azimuth;
    this.targetElevation = elevation;
  }

  _setupInteraction() {
    const getPos = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.lastState) return;
      const pos = getPos(e);
      this.isDragging = true;
      this.dragMoved = false;
      this.dragStart = pos;
      this.lastPointer = pos;
      this.canvas.setPointerCapture(e.pointerId);

      if (this.lastState.viewMode === 'contour') {
        this._pickContourParams(pos.x, pos.y);
      } else if (this.lastState.viewMode === 'slices') {
        this._pickSliceParams(pos.x, pos.y);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.lastState) return;
      const pos = getPos(e);

      if (!this.isDragging) {
        this.canvas.style.cursor =
          this.lastState.viewMode === 'surface3d' ? 'grab' : 'crosshair';
        return;
      }

      const dx = pos.x - this.lastPointer.x;
      const dy = pos.y - this.lastPointer.y;
      if (Math.hypot(pos.x - this.dragStart.x, pos.y - this.dragStart.y) > 5) {
        this.dragMoved = true;
      }
      this.lastPointer = pos;

      if (this.lastState.viewMode === 'surface3d') {
        if (e.shiftKey) {
          this._pickSurfaceVertex(pos.x, pos.y);
        } else {
          this.targetAzimuth -= dx * 0.0085;
          this.targetElevation = Math.max(0.16, Math.min(1.32, this.targetElevation + dy * 0.0075));
          this.azimuth = this.targetAzimuth;
          this.elevation = this.targetElevation;
          this.canvas.style.cursor = 'grabbing';
        }
      } else if (this.lastState.viewMode === 'contour') {
        this._pickContourParams(pos.x, pos.y);
      } else if (this.lastState.viewMode === 'slices') {
        this._pickSliceParams(pos.x, pos.y);
      }
    });

    const endDrag = (e) => {
      if (!this.isDragging) return;
      const pos = getPos(e);
      // Quick click on 3D surface places (m, b) directly at that point on the bowl!
      if (!this.dragMoved && this.lastState && this.lastState.viewMode === 'surface3d') {
        this._pickSurfaceVertex(pos.x, pos.y);
      }
      this.isDragging = false;
      this.canvas.style.cursor =
        this.lastState && this.lastState.viewMode === 'surface3d' ? 'grab' : 'crosshair';
    };

    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        if (!this.lastState || this.lastState.viewMode !== 'surface3d') return;
        e.preventDefault();
        this.zoom = Math.max(0.72, Math.min(1.45, this.zoom - e.deltaY * 0.0008));
      },
      { passive: false }
    );
  }

  _pickSurfaceVertex(px, py) {
    if (!this.projectedVertices || this.projectedVertices.length === 0) return;
    let best = null;
    let bestD2 = 28 * 28;
    for (const v of this.projectedVertices) {
      const d2 = (v.sx - px) ** 2 + (v.sy - py) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = v;
      }
    }
    if (best && this.callbacks.onSelectParams) {
      this.callbacks.onSelectParams(best.m, best.b);
    }
  }

  _getSurfaceSpan(ols) {
    // Centered around OLS minimum so the bowl is always symmetric and golden minimum sits cleanly inside!
    const mCenter = ols.m;
    const bCenter = ols.b;
    const mRadius = 5.5;
    const bRadius = 26.0;
    return {
      mCenter,
      bCenter,
      mRadius,
      bRadius,
      mMin: mCenter - mRadius,
      mMax: mCenter + mRadius,
      bMin: bCenter - bRadius,
      bMax: bCenter + bRadius
    };
  }

  _ensureMesh(points, ols) {
    const span = this._getSurfaceSpan(ols);
    // Build lightweight cache signature from points
    let sig = `${points.length}:${ols.m.toFixed(3)}:${ols.b.toFixed(3)}:`;
    for (let i = 0; i < points.length; i++) {
      sig += `${points[i].x.toFixed(2)},${points[i].y.toFixed(1)};`;
    }

    if (sig === this.meshCacheKey && this.meshGrid) {
      return { grid: this.meshGrid, span, maxJ: this.meshMaxJ, minJ: ols.mse };
    }

    const N = this.gridN;
    const grid = new Array(N + 1);
    let maxJ = ols.mse + 10;

    for (let i = 0; i <= N; i++) {
      grid[i] = new Array(N + 1);
      const u = i / N; // 0..1 along m
      const m = span.mMin + u * (span.mMax - span.mMin);
      for (let j = 0; j <= N; j++) {
        const v = j / N; // 0..1 along b
        const b = span.bMin + v * (span.bMax - span.bMin);
        const mse = computeMSEFast(points, m, b);
        if (mse > maxJ) maxJ = mse;
        grid[i][j] = {
          m,
          b,
          mse,
          nx: (u - 0.5) * 2, // -1..1
          ny: (v - 0.5) * 2  // -1..1
        };
      }
    }

    // Normalize height nz in [0..1.35]
    const jRange = Math.max(25, maxJ - ols.mse);
    for (let i = 0; i <= N; i++) {
      for (let j = 0; j <= N; j++) {
        const cell = grid[i][j];
        cell.nz = ((cell.mse - ols.mse) / jRange) * 1.32;
      }
    }

    this.meshCacheKey = sig;
    this.meshGrid = grid;
    this.meshMaxJ = maxJ;
    this.meshJRange = jRange;
    this.meshSpan = span;

    return { grid, span, maxJ, minJ: ols.mse };
  }

  _project3D(nx, ny, nz) {
    // Smooth camera orbit rotation around vertical Z-axis (nz is up)
    const cosA = Math.cos(this.azimuth);
    const sinA = Math.sin(this.azimuth);
    const cosE = Math.cos(this.elevation);
    const sinE = Math.sin(this.elevation);

    // Shift vertical origin so bowl sits nicely centered
    const zCentered = nz - 0.48;

    const rx = nx * cosA - ny * sinA;
    const ry = nx * sinA + ny * cosA;

    // Camera space: xRight = rx, yUp = zCentered * cosE - ry * sinE, depth = ry * cosE + zCentered * sinE
    const camX = rx;
    const camY = zCentered * cosE - ry * sinE;
    const camZ = ry * cosE + zCentered * sinE;

    const fovDist = 4.0;
    const persp = fovDist / Math.max(1.2, fovDist + camZ * 0.58);
    const scale = Math.min(this.width, this.height) * 0.34 * this.zoom * persp;

    const cx = this.width * 0.5;
    const cy = this.height * 0.55;

    return {
      sx: cx + camX * scale,
      sy: cy - camY * scale,
      depth: camZ,
      scale
    };
  }

  _paramToNormalized(m, b, mse, span, minJ, jRange) {
    const nx = ((m - span.mCenter) / span.mRadius);
    const ny = ((b - span.bCenter) / span.bRadius);
    const nz = ((mse - minJ) / jRange) * 1.32;
    return { nx, ny, nz };
  }

  render(state) {
    this.lastState = state;
    // Smooth camera interpolation
    this.azimuth += (this.targetAzimuth - this.azimuth) * 0.14;
    this.elevation += (this.targetElevation - this.elevation) * 0.14;

    const viewMode = state.viewMode || 'surface3d';
    if (viewMode === 'contour') {
      this._renderContour2D(state);
    } else if (viewMode === 'slices') {
      this._renderSlices1D(state);
    } else {
      this._renderSurface3D(state);
    }
  }

  _renderSurface3D(state) {
    const ctx = this.ctx;
    const { points, m, b, ols, evalStats, stepHistory = [], showSlices = false, showGradientVec = true, time = 0 } = state;
    const { grid, span, minJ } = this._ensureMesh(points, ols);
    const jRange = this.meshJRange;
    const N = this.gridN;

    const pal = getCanvasPalette();

    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, this.width, this.height);

    // Subtle ambient glow behind 3D surface
    const bg = ctx.createRadialGradient(
      this.width * 0.48,
      this.height * 0.54,
      10,
      this.width * 0.48,
      this.height * 0.54,
      Math.max(this.width, this.height) * 0.58
    );
    bg.addColorStop(0, pal.isLight ? 'rgba(59, 130, 246, 0.08)' : 'rgba(30, 72, 135, 0.16)');
    bg.addColorStop(1, pal.vignetteOuter);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, this.width, this.height);

    // Project all grid vertices & store for interactive click picking
    const projGrid = new Array(N + 1);
    const flatVerts = [];
    for (let i = 0; i <= N; i++) {
      projGrid[i] = new Array(N + 1);
      for (let j = 0; j <= N; j++) {
        const cell = grid[i][j];
        const p = this._project3D(cell.nx, cell.ny, cell.nz);
        const pv = { ...p, m: cell.m, b: cell.b, mse: cell.mse, nx: cell.nx, ny: cell.ny, nz: cell.nz };
        projGrid[i][j] = pv;
        flatVerts.push(pv);
      }
    }
    this.projectedVertices = flatVerts;

    // Build quads for Painter's Algorithm back-to-front depth sort
    const quads = [];
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const p00 = projGrid[i][j];
        const p10 = projGrid[i + 1][j];
        const p11 = projGrid[i + 1][j + 1];
        const p01 = projGrid[i][j + 1];
        const avgDepth = (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25;
        const avgNz = (p00.nz + p10.nz + p11.nz + p01.nz) * 0.25;

        // Compute approximate surface slope normal for realistic Manim shading
        const dzdx = (p10.nz - p00.nz) * N * 0.5;
        const dzdy = (p01.nz - p00.nz) * N * 0.5;
        const normLen = Math.hypot(dzdx, dzdy, 1);
        // Directional light from upper-left-front
        const light = Math.max(0.2, Math.min(1.0, (-dzdx * 0.42 - dzdy * 0.28 + 0.86) / normLen));

        quads.push({ p00, p10, p11, p01, avgDepth, avgNz, light });
      }
    }

    quads.sort((a, b) => b.avgDepth - a.avgDepth);

    // 1. Draw 3 colored base & vertical axes (Screenshot 4 signature: m violet, b magenta, J gold!)
    this._draw3DAxes(ctx, span, minJ, jRange);

    // 2. Render sorted translucent ocean-blue mesh quads + crisp wireframe grid
    for (let q = 0; q < quads.length; q++) {
      const { p00, p10, p11, p01, avgNz, light } = quads[q];
      const hNorm = Math.min(1, avgNz / 1.25);

      if (pal.isLight) {
        const r = Math.round((70 + 70 * (1 - hNorm)) * (0.7 + 0.3 * light));
        const g = Math.round((135 + 65 * (1 - hNorm)) * (0.7 + 0.3 * light));
        const bCol = Math.round((215 + 35 * (1 - hNorm * 0.4)) * (0.75 + 0.25 * light));
        ctx.fillStyle = `rgba(${r}, ${g}, ${bCol}, 0.52)`;
        ctx.strokeStyle = 'rgba(37, 99, 235, 0.24)';
      } else {
        const r = Math.round((16 + 26 * hNorm) * light);
        const g = Math.round((62 + 68 * (1 - hNorm * 0.35)) * light);
        const bCol = Math.round((118 + 95 * (1 - hNorm * 0.2)) * light);
        ctx.fillStyle = `rgba(${r}, ${g}, ${bCol}, 0.78)`;
        ctx.strokeStyle = `rgba(${Math.min(255, r + 52)}, ${Math.min(255, g + 68)}, ${Math.min(255, bCol + 70)}, 0.26)`;
      }
      ctx.lineWidth = 0.75;

      ctx.beginPath();
      ctx.moveTo(p00.sx, p00.sy);
      ctx.lineTo(p10.sx, p10.sy);
      ctx.lineTo(p11.sx, p11.sy);
      ctx.lineTo(p01.sx, p01.sy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // 3. Optional 1D Partial Derivative Cross-Section Ribbons draped on the 3D bowl!
    const inBounds =
      Math.abs(m - span.mCenter) <= span.mRadius * 1.15 &&
      Math.abs(b - span.bCenter) <= span.bRadius * 1.15;

    if (showSlices && inBounds) {
      // Slice along m (holding b constant) -> Violet curve
      ctx.save();
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.92)';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let s = 0; s <= 36; s++) {
        const sm = span.mMin + (s / 36) * (span.mMax - span.mMin);
        const sj = computeMSEFast(points, sm, b);
        const norm = this._paramToNormalized(sm, b, sj, span, minJ, jRange);
        const pr = this._project3D(norm.nx, norm.ny, norm.nz + 0.012);
        if (s === 0) ctx.moveTo(pr.sx, pr.sy);
        else ctx.lineTo(pr.sx, pr.sy);
      }
      ctx.stroke();

      // Slice along b (holding m constant) -> Magenta curve
      ctx.strokeStyle = 'rgba(244, 114, 182, 0.92)';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let s = 0; s <= 36; s++) {
        const sb = span.bMin + (s / 36) * (span.bMax - span.bMin);
        const sj = computeMSEFast(points, m, sb);
        const norm = this._paramToNormalized(m, sb, sj, span, minJ, jRange);
        const pr = this._project3D(norm.nx, norm.ny, norm.nz + 0.012);
        if (s === 0) ctx.moveTo(pr.sx, pr.sy);
        else ctx.lineTo(pr.sx, pr.sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 4. Golden Optimum Minimum Orb at (ols.m, ols.b, ols.mse) — Screenshot 4 lower valley golden glow!
    const optNorm = this._paramToNormalized(ols.m, ols.b, ols.mse, span, minJ, jRange);
    const optProj = this._project3D(optNorm.nx, optNorm.ny, optNorm.nz + 0.018);
    this._drawGlowingOrb(ctx, optProj.sx, optProj.sy, {
      coreColor: '#fef3c7',
      midColor: 'rgba(245, 182, 91, 0.85)',
      outerColor: 'rgba(245, 158, 11, 0)',
      coreRadius: 5.2,
      haloRadius: 21 + 2.5 * Math.sin(time * 2.8)
    });

    // 5. Gradient Descent Step-by-Step Trajectory Trail across the 3D surface!
    if (stepHistory.length > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(125, 211, 252, 0.88)';
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      let started = false;
      for (let k = 0; k < stepHistory.length; k++) {
        const st = stepHistory[k];
        // Subdivide segment so curve hugs parabolic surface
        if (k > 0) {
          const prev = stepHistory[k - 1];
          for (let sub = 1; sub <= 4; sub++) {
            const t = sub / 4;
            const im = prev.m + (st.m - prev.m) * t;
            const ib = prev.b + (st.b - prev.b) * t;
            const ij = computeMSEFast(points, im, ib);
            const cNorm = this._paramToNormalized(
              clamp(im, span.mMin - 1, span.mMax + 1),
              clamp(ib, span.bMin - 5, span.bMax + 5),
              Math.min(ij, minJ + jRange * 1.45),
              span,
              minJ,
              jRange
            );
            const cp = this._project3D(cNorm.nx, cNorm.ny, cNorm.nz + 0.02);
            ctx.lineTo(cp.sx, cp.sy);
          }
        } else {
          const cNorm = this._paramToNormalized(
            clamp(st.m, span.mMin - 1, span.mMax + 1),
            clamp(st.b, span.bMin - 5, span.bMax + 5),
            Math.min(st.mse, minJ + jRange * 1.45),
            span,
            minJ,
            jRange
          );
          const cp = this._project3D(cNorm.nx, cNorm.ny, cNorm.nz + 0.02);
          ctx.moveTo(cp.sx, cp.sy);
          started = true;
        }
      }
      if (started) ctx.stroke();

      // Draw crisp glowing step nodes along the history trail
      for (let k = 0; k < stepHistory.length - 1; k++) {
        const st = stepHistory[k];
        const cNorm = this._paramToNormalized(
          clamp(st.m, span.mMin - 1, span.mMax + 1),
          clamp(st.b, span.bMin - 5, span.bMax + 5),
          Math.min(st.mse, minJ + jRange * 1.45),
          span,
          minJ,
          jRange
        );
        const cp = this._project3D(cNorm.nx, cNorm.ny, cNorm.nz + 0.022);
        ctx.fillStyle = k === 0 ? '#93c5fd' : '#38bdf8';
        ctx.beginPath();
        ctx.arc(cp.sx, cp.sy, k === 0 ? 3.6 : 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 6. Current Parameter Orb (m, b, J) + Downhill Negative Gradient Arrow!
    const clampedM = clamp(m, span.mMin - 0.8, span.mMax + 0.8);
    const clampedB = clamp(b, span.bMin - 4.0, span.bMax + 4.0);
    const clampedJ = Math.min(evalStats.mse, minJ + jRange * 1.45);
    const curNorm = this._paramToNormalized(clampedM, clampedB, clampedJ, span, minJ, jRange);
    const curProj = this._project3D(curNorm.nx, curNorm.ny, curNorm.nz + 0.024);

    // Draw downhill gradient vector arrow (-∇J) tangent to the surface
    if (showGradientVec) {
      const gradMag = Math.hypot(evalStats.dJdm * span.mRadius, evalStats.dJdb * span.bRadius);
      if (gradMag > 1.2) {
        const stepScale = Math.min(0.32, 0.08 + gradMag * 0.0005) / gradMag;
        const dm = -evalStats.dJdm * span.mRadius * span.mRadius * stepScale * 0.08;
        const db = -evalStats.dJdb * span.bRadius * span.bRadius * stepScale * 0.08;
        // Normalize visual arrow length cleanly in normalized (nx, ny) space
        const dnxRaw = -(evalStats.dJdm * span.mRadius);
        const dnyRaw = -(evalStats.dJdb * span.bRadius);
        const nLen = Math.hypot(dnxRaw, dnyRaw);
        const arrowLen = Math.min(0.34, Math.max(0.12, nLen / 950));
        const targetM = clampedM + (dnxRaw / nLen) * arrowLen * span.mRadius;
        const targetB = clampedB + (dnyRaw / nLen) * arrowLen * span.bRadius;
        const targetJ = computeMSEFast(points, targetM, targetB);
        const tipNorm = this._paramToNormalized(
          targetM,
          targetB,
          Math.min(targetJ, minJ + jRange * 1.45),
          span,
          minJ,
          jRange
        );
        const tipProj = this._project3D(tipNorm.nx, tipNorm.ny, tipNorm.nz + 0.028);
        void dm;
        void db;
        drawArrow2D(ctx, curProj.sx, curProj.sy, tipProj.sx, tipProj.sy, '#38bdf8', 2.4);
      }
    }

    // Current Glowing Orb
    this._drawGlowingOrb(ctx, curProj.sx, curProj.sy, {
      coreColor: pal.isLight ? '#1e3a8a' : '#ffffff',
      midColor: pal.isLight ? 'rgba(59, 130, 246, 0.55)' : 'rgba(147, 197, 253, 0.85)',
      outerColor: 'rgba(59, 130, 246, 0)',
      coreRadius: 5.8,
      haloRadius: 23
    });

    // Subtle corner legend & interaction hint
    this._draw3DLegendOverlay(ctx, m, b, evalStats.mse, ols, pal);

    ctx.restore();
  }

  _draw3DAxes(ctx, span, minJ, jRange) {
    // Anchor axes at corner (-1, -1, 0) matching Screenshot 4!
    const origin = this._project3D(-1, -1, 0);
    const mEnd = this._project3D(1.06, -1, 0);
    const bEnd = this._project3D(-1, 1.06, 0);
    const jEnd = this._project3D(-1, -1, 1.38);

    ctx.save();
    ctx.lineCap = 'round';

    // m axis (Violet-Indigo)
    ctx.strokeStyle = '#8b7cf8';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(origin.sx, origin.sy);
    ctx.lineTo(mEnd.sx, mEnd.sy);
    ctx.stroke();

    // b axis (Magenta-Pink)
    ctx.strokeStyle = '#ec4899';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(origin.sx, origin.sy);
    ctx.lineTo(bEnd.sx, bEnd.sy);
    ctx.stroke();

    // J axis (Warm Gold)
    ctx.strokeStyle = '#e8b468';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(origin.sx, origin.sy);
    ctx.lineTo(jEnd.sx, jEnd.sy);
    ctx.stroke();

    // Axis endpoint labels
    ctx.font = '600 12px "SF Mono", "JetBrains Mono", Menlo, monospace';
    ctx.fillStyle = '#a78bfa';
    ctx.textAlign = 'center';
    ctx.fillText('m (slope)', mEnd.sx, mEnd.sy + 15);

    ctx.fillStyle = '#f472b6';
    ctx.fillText('b (intercept)', bEnd.sx + 8, bEnd.sy + 14);

    ctx.fillStyle = '#fbbf24';
    ctx.fillText('J (MSE)', jEnd.sx, jEnd.sy - 10);

    void span;
    void minJ;
    void jRange;
    ctx.restore();
  }

  _drawGlowingOrb(ctx, x, y, opts) {
    ctx.save();
    const grad = ctx.createRadialGradient(x, y, 1, x, y, opts.haloRadius);
    grad.addColorStop(0, opts.coreColor);
    grad.addColorStop(0.28, opts.midColor);
    grad.addColorStop(1, opts.outerColor);

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, opts.haloRadius, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = opts.coreColor;
    ctx.beginPath();
    ctx.arc(x, y, opts.coreRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

    _draw3DLegendOverlay(ctx, m, b, mse, ols, pal) {
      ctx.save();
      const x = 14;
      let y = this.height - 62;
      ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'left';

      ctx.fillStyle = pal.isLight ? '#1e3a8a' : '#ffffff';
      ctx.beginPath();
      ctx.arc(x + 5, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = pal.isLight ? '#1e293b' : 'rgba(226, 232, 240, 0.85)';
      ctx.fillText(`Current: m=${m.toFixed(2)}, b=${b.toFixed(1)}, J=${mse.toFixed(1)}`, x + 15, y + 4);

      y += 20;
      ctx.fillStyle = pal.isLight ? '#d97706' : '#f5b65b';
      ctx.beginPath();
      ctx.arc(x + 5, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = pal.isLight ? '#92400e' : 'rgba(253, 230, 138, 0.88)';
      ctx.fillText(`Minimum: m*=${ols.m.toFixed(2)}, b*=${ols.b.toFixed(1)}, J*=${ols.mse.toFixed(1)}`, x + 15, y + 4);

      y += 19;
      ctx.fillStyle = pal.mutedText;
      ctx.fillText('Drag to rotate 3D · Click bowl to place (m, b)', x + 2, y + 4);

      ctx.restore();
    }

    // =========================================================================
    // 2D TOPOGRAPHIC CONTOUR VIEW
    // =========================================================================
    _getContourRect() {
      const pad = { top: 36, right: 28, bottom: 52, left: 60 };
      return {
        x: pad.left,
        y: pad.top,
        w: Math.max(60, this.width - pad.left - pad.right),
        h: Math.max(60, this.height - pad.top - pad.bottom)
      };
    }

    _pickContourParams(px, py) {
      if (!this.lastState) return;
      const span = this._getSurfaceSpan(this.lastState.ols);
      const rect = this._getContourRect();
      const u = clamp((px - rect.x) / rect.w, 0, 1);
      const v = clamp(1 - (py - rect.y) / rect.h, 0, 1);
      const m = span.mMin + u * (span.mMax - span.mMin);
      const b = span.bMin + v * (span.bMax - span.bMin);
      if (this.callbacks.onSelectParams) {
        this.callbacks.onSelectParams(m, b);
      }
    }

    _renderContour2D(state) {
      const ctx = this.ctx;
      const pal = getCanvasPalette();
      const { points, m, b, ols, evalStats, stepHistory = [], time = 0 } = state;
      const { span, minJ } = this._ensureMesh(points, ols);
      const jRange = this.meshJRange;
      const rect = this._getContourRect();

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      ctx.fillStyle = pal.canvasBg;
      ctx.fillRect(0, 0, this.width, this.height);

      // Cache smooth pixel heatmap + iso-contour bands offscreen (include theme in cacheSig!)
      const cacheSig = `${this.meshCacheKey}:${Math.round(rect.w)}x${Math.round(rect.h)}:${pal.isLight ? 'L' : 'D'}`;
      if (cacheSig !== this.contourCacheKey) {
        const off = document.createElement('canvas');
        const cw = Math.max(1, Math.round(rect.w));
        const ch = Math.max(1, Math.round(rect.h));
        off.width = cw;
        off.height = ch;
        const octx = off.getContext('2d');
        const img = octx.createImageData(cw, ch);
        const data = img.data;

        for (let py = 0; py < ch; py++) {
          const v = 1 - py / ch;
          const pb = span.bMin + v * (span.bMax - span.bMin);
          for (let px = 0; px < cw; px++) {
            const u = px / cw;
            const pm = span.mMin + u * (span.mMax - span.mMin);
            const mse = computeMSEFast(points, pm, pb);
            const norm = Math.sqrt(Math.max(0, mse - minJ) / jRange);

            const band = (norm * 11) % 1;
            const isLine = band < 0.065;
            const idx = (py * cw + px) * 4;

            if (pal.isLight) {
              const cNorm = Math.min(1, norm);
              const baseR = Math.round(238 - 52 * cNorm);
              const baseG = Math.round(244 - 38 * cNorm);
              const baseB = Math.round(255 - 12 * cNorm);
              data[idx] = isLine ? Math.max(0, baseR - 45) : baseR;
              data[idx + 1] = isLine ? Math.max(0, baseG - 35) : baseG;
              data[idx + 2] = isLine ? Math.max(0, baseB - 15) : baseB;
              data[idx + 3] = 255;
            } else {
              const baseR = Math.round(10 + 30 * Math.min(1, norm));
              const baseG = Math.round(32 + 65 * (1 - Math.min(1, norm * 0.75)));
              const baseB = Math.round(74 + 92 * (1 - Math.min(1, norm * 0.65)));
              data[idx] = isLine ? Math.min(255, baseR + 48) : baseR;
              data[idx + 1] = isLine ? Math.min(255, baseG + 65) : baseG;
              data[idx + 2] = isLine ? Math.min(255, baseB + 75) : baseB;
              data[idx + 3] = 240;
            }
          }
        }
        octx.putImageData(img, 0, 0);
        this.contourOffscreen = off;
        this.contourCacheKey = cacheSig;
      }

      if (this.contourOffscreen) {
        ctx.drawImage(this.contourOffscreen, rect.x, rect.y, rect.w, rect.h);
      }

      // Border & axes
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);

      const toX = (pm) => rect.x + ((pm - span.mMin) / (span.mMax - span.mMin)) * rect.w;
      const toY = (pb) => rect.y + rect.h - ((pb - span.bMin) / (span.bMax - span.bMin)) * rect.h;

      // Axis ticks
      ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.fillStyle = pal.isLight ? '#6d28d9' : '#c4b5fd';
      ctx.textAlign = 'center';
      for (let k = 0; k <= 4; k++) {
        const tm = span.mMin + (k / 4) * (span.mMax - span.mMin);
        const sx = toX(tm);
        ctx.fillText(tm.toFixed(1), sx, rect.y + rect.h + 15);
      }
      ctx.fillStyle = pal.isLight ? '#5b21b6' : '#a78bfa';
      ctx.font = '600 12.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText('Slope m', rect.x + rect.w * 0.5, this.height - 10);

      ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.fillStyle = pal.isLight ? '#be185d' : '#fbcfe8';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let k = 0; k <= 4; k++) {
        const tb = span.bMin + (k / 4) * (span.bMax - span.bMin);
        const sy = toY(tb);
        ctx.fillText(tb.toFixed(0), rect.x - 8, sy);
      }
      ctx.save();
      ctx.translate(16, rect.y + rect.h * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = pal.isLight ? '#be185d' : '#f472b6';
      ctx.font = '600 12.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Intercept b', 0, 0);
      ctx.restore();

      // Clip inner markers
      ctx.save();
      ctx.beginPath();
      ctx.rect(rect.x, rect.y, rect.w, rect.h);
      ctx.clip();

      // Trajectory trail
      if (stepHistory.length > 1) {
        ctx.strokeStyle = '#7dd3fc';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < stepHistory.length; i++) {
          const sx = toX(stepHistory[i].m);
          const sy = toY(stepHistory[i].b);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        for (let i = 0; i < stepHistory.length - 1; i++) {
          ctx.fillStyle = '#38bdf8';
          ctx.beginPath();
          ctx.arc(toX(stepHistory[i].m), toY(stepHistory[i].b), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Golden minimum orb
      this._drawGlowingOrb(ctx, toX(ols.m), toY(ols.b), {
        coreColor: '#fef3c7',
        midColor: 'rgba(245, 182, 91, 0.9)',
        outerColor: 'rgba(245, 158, 11, 0)',
        coreRadius: 5,
        haloRadius: 19 + 2 * Math.sin(time * 3)
      });

      // Current orb + negative gradient arrow
      const curX = toX(clamp(m, span.mMin, span.mMax));
      const curY = toY(clamp(b, span.bMin, span.bMax));
      const gx = -(evalStats.dJdm * span.mRadius);
      const gy = evalStats.dJdb * span.bRadius; // screen Y is inverted
      const glen = Math.hypot(gx, gy);
      if (glen > 1.5) {
        const pixLen = Math.min(48, Math.max(18, glen * 0.08));
        drawArrow2D(ctx, curX, curY, curX + (gx / glen) * pixLen, curY + (gy / glen) * pixLen, '#38bdf8', 2.2);
      }

      this._drawGlowingOrb(ctx, curX, curY, {
        coreColor: '#ffffff',
        midColor: 'rgba(147, 197, 253, 0.9)',
        outerColor: 'rgba(59, 130, 246, 0)',
        coreRadius: 5.5,
        haloRadius: 20
      });

      ctx.restore();
      ctx.restore();
    }

    // =========================================================================
    // 1D PARTIAL DERIVATIVE PARABOLA SLICES VIEW (dJ/dm and dJ/db)
    // =========================================================================
    _pickSliceParams(px, py) {
      if (!this.lastState) return;
      const span = this._getSurfaceSpan(this.lastState.ols);
      const halfH = this.height * 0.5;
      const padL = 58;
      const padR = 24;
      const w = Math.max(50, this.width - padL - padR);
      const t = clamp((px - padL) / w, 0, 1);

      if (py < halfH) {
        const newM = span.mMin + t * (span.mMax - span.mMin);
        if (this.callbacks.onSelectParams) this.callbacks.onSelectParams(newM, this.lastState.b);
      } else {
        const newB = span.bMin + t * (span.bMax - span.bMin);
        if (this.callbacks.onSelectParams) this.callbacks.onSelectParams(this.lastState.m, newB);
      }
    }

    _renderSlices1D(state) {
      const ctx = this.ctx;
      const pal = getCanvasPalette();
      const { points, m, b, ols, evalStats } = state;
      const { span, minJ } = this._ensureMesh(points, ols);

      ctx.save();
      ctx.scale(this.dpr, this.dpr);
      ctx.fillStyle = pal.canvasBg;
      ctx.fillRect(0, 0, this.width, this.height);

      const halfH = this.height * 0.5;

      // Top subplot: J(m) holding b fixed -> slope of tangent is ∂J/∂m!
      this._drawSingleParabolaSlice(ctx, {
        box: { x: 56, y: 26, w: this.width - 80, h: halfH - 58 },
        paramMin: span.mMin,
        paramMax: span.mMax,
        paramVal: m,
        gradVal: evalStats.dJdm,
        curMSE: evalStats.mse,
        minJ,
        evalFn: (val) => computeMSEFast(points, val, b),
        color: pal.isLight ? '#7c3aed' : '#a78bfa',
        title: `Slice along Slope m (b fixed at ${b.toFixed(1)})  →  ∂J/∂m = ${evalStats.dJdm.toFixed(1)}`,
      xLabel: 'Slope m',
        pal
      });

      // Divider
      ctx.strokeStyle = pal.gridStroke;
      ctx.beginPath();
      ctx.moveTo(16, halfH);
      ctx.lineTo(this.width - 16, halfH);
      ctx.stroke();

      // Bottom subplot: J(b) holding m fixed -> slope of tangent is ∂J/∂b!
      this._drawSingleParabolaSlice(ctx, {
        box: { x: 56, y: halfH + 26, w: this.width - 80, h: halfH - 58 },
        paramMin: span.bMin,
        paramMax: span.bMax,
        paramVal: b,
        gradVal: evalStats.dJdb,
        curMSE: evalStats.mse,
        minJ,
        evalFn: (val) => computeMSEFast(points, m, val),
        color: pal.isLight ? '#db2777' : '#f472b6',
        title: `Slice along Intercept b (m fixed at ${m.toFixed(2)})  →  ∂J/∂b = ${evalStats.dJdb.toFixed(1)}`,
      xLabel: 'Intercept b',
        pal
      });

      ctx.restore();
    }

    _drawSingleParabolaSlice(ctx, cfg) {
      const { box, paramMin, paramMax, paramVal, gradVal, curMSE, minJ, evalFn, color, title, pal } = cfg;
      const samples = 48;
      const vals = [];
      let maxY = minJ + 40;
      for (let i = 0; i <= samples; i++) {
        const p = paramMin + (i / samples) * (paramMax - paramMin);
        const j = evalFn(p);
        if (j > maxY) maxY = j;
        vals.push({ p, j });
      }

      const toX = (p) => box.x + ((p - paramMin) / (paramMax - paramMin)) * box.w;
      const toY = (j) => box.y + box.h - ((j - minJ) / Math.max(10, maxY - minJ)) * box.h;

      // Title
      ctx.fillStyle = pal.axisTitle;
      ctx.font = '600 11.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(title, box.x, box.y - 9);

      // Axes
      ctx.strokeStyle = pal.axisStroke;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(box.x, box.y);
      ctx.lineTo(box.x, box.y + box.h);
      ctx.lineTo(box.x + box.w, box.y + box.h);
      ctx.stroke();

      // Parabola curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x, box.y - 4, box.w, box.h + 6);
      ctx.clip();

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < vals.length; i++) {
        const sx = toX(vals[i].p);
        const sy = toY(vals[i].j);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // Tangent slope line at current parameter!
      const deltaP = (paramMax - paramMin) * 0.18;
      const tx0 = toX(paramVal - deltaP);
      const ty0 = toY(curMSE - gradVal * deltaP);
      const tx1 = toX(paramVal + deltaP);
      const ty1 = toY(curMSE + gradVal * deltaP);

      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(tx0, ty0);
      ctx.lineTo(tx1, ty1);
      ctx.stroke();
      ctx.setLineDash([]);

      // Current orb + downhill arrow along parameter axis
      const cx = toX(clamp(paramVal, paramMin, paramMax));
      const cy = toY(Math.min(curMSE, maxY));
      if (Math.abs(gradVal) > 0.4) {
        const dir = gradVal > 0 ? -1 : 1; // Move opposite to gradient!
        drawArrow2D(ctx, cx, cy, cx + dir * 32, cy, '#38bdf8', 2.2);
      }
      this._drawGlowingOrb(ctx, cx, cy, {
        coreColor: '#ffffff',
        midColor: 'rgba(147, 197, 253, 0.85)',
        outerColor: 'rgba(59, 130, 246, 0)',
        coreRadius: 4.8,
        haloRadius: 15
      });

      ctx.restore();

      // Min/Max ticks
      ctx.fillStyle = 'rgba(148, 163, 184, 0.75)';
      ctx.font = '500 10.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(paramMin.toFixed(1), box.x, box.y + box.h + 14);
      ctx.textAlign = 'center';
      ctx.fillText(`${paramVal.toFixed(2)}`, toX(clamp(paramVal, paramMin, paramMax)), box.y + box.h + 14);
      ctx.textAlign = 'right';
      ctx.fillText(paramMax.toFixed(1), box.x + box.w, box.y + box.h + 14);
    }
  }

function drawArrow2D(ctx, x1, y1, x2, y2, color, width = 2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 3) return;
  const angle = Math.atan2(dy, dx);
  const head = Math.min(9, len * 0.42);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
