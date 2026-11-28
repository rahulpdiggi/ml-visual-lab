// Interactive Neural Network Architecture & Signal-Flow Diagram Renderer
// Draws Input Dose -> Top Blue Hidden Node & Bottom Orange Hidden Node (with live Activation mini-plots!)
// -> Sum + Final Bias -> Predicted Effectiveness, with animated Forward & Backward (Backprop) signal pulses!

import { activate, forwardSingle } from './nn_math.js';
import { getCanvasPalette } from './theme.js';

export class NNArchitectureRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = 560;
    this.height = 250;
    this.paramHitBoxes = [];
    this.hoveredParam = null;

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

  _setupInteraction() {
    const getPos = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    this.canvas.addEventListener('pointermove', (e) => {
      const pos = getPos(e);
      let found = null;
      for (const box of this.paramHitBoxes) {
        if (pos.x >= box.x && pos.x <= box.x + box.w && pos.y >= box.y && pos.y <= box.y + box.h) {
          found = box.key;
          break;
        }
      }
      this.hoveredParam = found;
      this.canvas.style.cursor = found ? 'pointer' : 'default';
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      const pos = getPos(e);
      for (const box of this.paramHitBoxes) {
        if (pos.x >= box.x && pos.x <= box.x + box.w && pos.y >= box.y && pos.y <= box.y + box.h) {
          if (this.callbacks.onSelectParam) {
            this.callbacks.onSelectParam(box.key);
          }
          break;
        }
      }
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.hoveredParam = null;
    });
  }

  render(state) {
    const ctx = this.ctx;
    const {
      params,
      actType = 'softplus',
      probeDose = 0.5,
      selectedParam = 'b3',
      activePath = 'all', // 'all' | 'top' | 'bottom'
      hideUnknownB3 = false,
      grads = null,
      backpropFlash = 0, // 0..1 decaying wave from right to left!
      backpropMode = 'b3_only',
      time = 0
    } = state;

    const pal = getCanvasPalette();
    const fwd = forwardSingle(probeDose, params, actType);
    this.paramHitBoxes = [];

    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const w = this.width;
    const h = this.height;

    ctx.fillStyle = pal.canvasBg;
    ctx.fillRect(0, 0, w, h);

    // Subtle ambient glow
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.5, 10, w * 0.5, h * 0.5, w * 0.6);
    bg.addColorStop(0, pal.isLight ? 'rgba(59, 130, 246, 0.06)' : 'rgba(30, 58, 138, 0.10)');
    bg.addColorStop(1, pal.vignetteOuter);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Responsive node coordinates matching the textbook left-to-right flow
    const inBox = { x: Math.max(14, w * 0.04), y: h * 0.5 - 24, w: 56, h: 48 };
    const hidW = Math.min(82, Math.max(62, w * 0.135));
    const hidH = Math.min(64, Math.max(50, h * 0.27));
    const hidX = w * 0.40 - hidW * 0.5;
    const topNode = { x: hidX, y: h * 0.23 - hidH * 0.5, w: hidW, h: hidH };
    const botNode = { x: hidX, y: h * 0.77 - hidH * 0.5, w: hidW, h: hidH };

    const sumPos = { x: w * 0.71, y: h * 0.5, r: 17 };
    const outBox = { x: w - Math.max(70, w * 0.13), y: h * 0.5 - 24, w: 58, h: 48 };

    const topAlpha = activePath === 'bottom' ? 0.22 : 1.0;
    const botAlpha = activePath === 'top' ? 0.22 : 1.0;

    // 1. Connections & Animated Signal Particles
    // Input -> Top Hidden
    const pInRight = { x: inBox.x + inBox.w, y: inBox.y + inBox.h * 0.38 };
    const pTopLeft = { x: topNode.x, y: topNode.y + topNode.h * 0.5 };
    this._drawConnection(ctx, pInRight, pTopLeft, '#38bdf8', topAlpha, time, backpropFlash, backpropMode === 'all7');

    // Input -> Bottom Hidden
    const pInRightBot = { x: inBox.x + inBox.w, y: inBox.y + inBox.h * 0.62 };
    const pBotLeft = { x: botNode.x, y: botNode.y + botNode.h * 0.5 };
    this._drawConnection(ctx, pInRightBot, pBotLeft, '#fb923c', botAlpha, time, backpropFlash, backpropMode === 'all7');

    // Top Hidden -> Sum
    const pTopRight = { x: topNode.x + topNode.w, y: topNode.y + topNode.h * 0.5 };
    const pSumTop = { x: sumPos.x - sumPos.r * 0.75, y: sumPos.y - sumPos.r * 0.55 };
    this._drawConnection(ctx, pTopRight, pSumTop, '#38bdf8', topAlpha, time + 0.3, backpropFlash, backpropMode !== 'b3_only');

    // Bottom Hidden -> Sum
    const pBotRight = { x: botNode.x + botNode.w, y: botNode.y + botNode.h * 0.5 };
    const pSumBot = { x: sumPos.x - sumPos.r * 0.75, y: sumPos.y + sumPos.r * 0.55 };
    this._drawConnection(ctx, pBotRight, pSumBot, '#fb923c', botAlpha, time + 0.3, backpropFlash, backpropMode !== 'b3_only');

    // Sum -> Output (Final Bias b3 lives on this arrow!)
    const pSumRight = { x: sumPos.x + sumPos.r, y: sumPos.y };
    const pOutLeft = { x: outBox.x, y: outBox.y + outBox.h * 0.5 };
    this._drawConnection(ctx, pSumRight, pOutLeft, '#34d399', 1.0, time + 0.6, backpropFlash, true);

    // 2. Clickable Weight & Bias Badges Along Connections!
    this._drawParamBadge(ctx, {
      key: 'w1',
      x: lerp(pInRight.x, pTopLeft.x, 0.34),
      y: lerp(pInRight.y, pTopLeft.y, 0.34) - 9,
      text: `× ${params.w1.toFixed(1)}`,
      color: '#38bdf8',
      alpha: topAlpha,
      selected: selectedParam === 'w1'
    });
    this._drawParamBadge(ctx, {
      key: 'b1',
      x: lerp(pInRight.x, pTopLeft.x, 0.74),
      y: lerp(pInRight.y, pTopLeft.y, 0.74) - 10,
      text: `${params.b1 >= 0 ? '+' : '−'} ${Math.abs(params.b1).toFixed(2)}`,
      color: '#93c5fd',
      alpha: topAlpha,
      selected: selectedParam === 'b1'
    });

    this._drawParamBadge(ctx, {
      key: 'w2',
      x: lerp(pInRightBot.x, pBotLeft.x, 0.34),
      y: lerp(pInRightBot.y, pBotLeft.y, 0.34) + 10,
      text: `× ${params.w2.toFixed(2)}`,
      color: '#fb923c',
      alpha: botAlpha,
      selected: selectedParam === 'w2'
    });
    this._drawParamBadge(ctx, {
      key: 'b2',
      x: lerp(pInRightBot.x, pBotLeft.x, 0.74),
      y: lerp(pInRightBot.y, pBotLeft.y, 0.74) + 10,
      text: `${params.b2 >= 0 ? '+' : '−'} ${Math.abs(params.b2).toFixed(2)}`,
      color: '#fdba74',
      alpha: botAlpha,
      selected: selectedParam === 'b2'
    });

    this._drawParamBadge(ctx, {
      key: 'w3',
      x: lerp(pTopRight.x, pSumTop.x, 0.50),
      y: lerp(pTopRight.y, pSumTop.y, 0.50) - 8,
      text: `× ${params.w3.toFixed(2)}`,
      color: '#38bdf8',
      alpha: topAlpha,
      selected: selectedParam === 'w3'
    });
    this._drawParamBadge(ctx, {
      key: 'w4',
      x: lerp(pBotRight.x, pSumBot.x, 0.50),
      y: lerp(pBotRight.y, pSumBot.y, 0.50) + 9,
      text: `× ${params.w4.toFixed(2)}`,
      color: '#fb923c',
      alpha: botAlpha,
      selected: selectedParam === 'w4'
    });

    const b3Label = hideUnknownB3
      ? '+ ???'
      : `${params.b3 >= 0 ? '+' : '−'} ${Math.abs(params.b3).toFixed(2)}`;
    this._drawParamBadge(ctx, {
      key: 'b3',
      x: lerp(pSumRight.x, pOutLeft.x, 0.50),
      y: pSumRight.y - 14,
      text: b3Label,
      color: '#f472b6',
      alpha: 1.0,
      selected: selectedParam === 'b3',
      pulseGlow: backpropFlash
    });

    // Show live gradient above b3 when backprop flashes or when b3 is selected
    if (grads && (backpropFlash > 0.08 || selectedParam === 'b3')) {
      const gVal = grads[selectedParam] ?? grads.b3;
      ctx.save();
      ctx.font = '600 10px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.fillStyle = backpropFlash > 0.1 ? '#fde047' : 'rgba(244, 114, 182, 0.85)';
      ctx.textAlign = 'center';
      ctx.fillText(
        `∂SSR/∂${selectedParam} = ${gVal >= 0 ? '+' : ''}${gVal.toFixed(2)}`,
        lerp(pSumRight.x, pOutLeft.x, 0.50),
        pSumRight.y + 21
      );
      ctx.restore();
    }

    // 3. Input Node Box ("Dose")
    this._drawIOBox(ctx, inBox, {
      labelTop: 'Dose',
      labelSub: '(Input x)',
      valueText: probeDose.toFixed(2),
      borderColor: pal.isLight ? '#64748b' : '#94a3b8',
      valueColor: pal.axisTitle,
      pal
    });

    // 4. Top & Bottom Hidden Layer Activation Boxes
    this._drawActivationNode(ctx, topNode, {
      actType,
      zVal: fwd.z1,
      aVal: fwd.a1,
      weightedVal: fwd.blue,
      borderColor: '#3b82f6',
      curveColor: pal.isLight ? '#2563eb' : '#60a5fa',
      alpha: topAlpha,
      title: `z₁=${fwd.z1.toFixed(1)} → a₁=${fwd.a1.toFixed(2)}`,
      pal
    });

    this._drawActivationNode(ctx, botNode, {
      actType,
      zVal: fwd.z2,
      aVal: fwd.a2,
      weightedVal: fwd.orange,
      borderColor: '#f97316',
      curveColor: pal.isLight ? '#ea580c' : '#fb923c',
      alpha: botAlpha,
      title: `z₂=${fwd.z2.toFixed(1)} → a₂=${fwd.a2.toFixed(2)}`,
      pal
    });

    // 5. Summation Junction (Σ)
    ctx.save();
    ctx.fillStyle = pal.nodeCardBg;
    ctx.strokeStyle = pal.isLight ? '#059669' : '#34d399';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(sumPos.x, sumPos.y, sumPos.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = pal.isLight ? '#047857' : '#a7f3d0';
    ctx.font = '700 13px "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Σ', sumPos.x, sumPos.y + 0.5);

    ctx.fillStyle = pal.isLight ? '#065f46' : 'rgba(167, 243, 208, 0.78)';
    ctx.font = '500 10px "SF Mono", Menlo, monospace';
    ctx.fillText(`${fwd.preBiasSum.toFixed(2)}`, sumPos.x, sumPos.y + sumPos.r + 11);
    ctx.restore();

    // 6. Output Node Box ("Effectiveness ŷ")
    this._drawIOBox(ctx, outBox, {
      labelTop: 'Effectiveness',
      labelSub: '(Output ŷ)',
      valueText: fwd.yHat.toFixed(2),
      borderColor: '#10b981',
      valueColor: pal.isLight ? '#047857' : '#34d399',
      glow: true,
      pal
    });

    // Subtle footer hint
    ctx.fillStyle = pal.mutedText;
    ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('Click any weight (×) or bias (+) pill to inspect its loss curve', 12, h - 7);

    ctx.restore();
  }

  _drawConnection(ctx, p1, p2, color, alpha, phase, backpropFlash, showBackpropWave) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    // Small arrowhead at destination
    const ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
    const hl = 6.5;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(p2.x, p2.y);
    ctx.lineTo(p2.x - hl * Math.cos(ang - 0.45), p2.y - hl * Math.sin(ang - 0.45));
    ctx.lineTo(p2.x - hl * Math.cos(ang + 0.45), p2.y - hl * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();

    // Gentle forward signal particle (Left -> Right)
    const fwdT = (phase * 0.45) % 1;
    const fx = lerp(p1.x, p2.x, fwdT);
    const fy = lerp(p1.y, p2.y, fwdT);
    ctx.fillStyle = '#ffffff';
    ctx.globalAlpha = alpha * 0.65;
    ctx.beginPath();
    ctx.arc(fx, fy, 2.2, 0, Math.PI * 2);
    ctx.fill();

    // Dramatic BACKPROPAGATION gradient pulse (Right -> Left!)
    if (showBackpropWave && backpropFlash > 0.02) {
      const bT = backpropFlash; // Starts at 1.0 (right) and sweeps to 0.0 (left)!
      const bx = lerp(p1.x, p2.x, bT);
      const by = lerp(p1.y, p2.y, bT);
      const grad = ctx.createRadialGradient(bx, by, 1, bx, by, 13);
      grad.addColorStop(0, '#fef08a');
      grad.addColorStop(0.45, 'rgba(244, 114, 182, 0.9)');
      grad.addColorStop(1, 'rgba(244, 114, 182, 0)');
      ctx.globalAlpha = Math.min(1, backpropFlash * 1.4);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(bx, by, 13, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  _drawParamBadge(ctx, cfg) {
    const pal = getCanvasPalette();
    const { key, x, y, text, color, alpha, selected, pulseGlow = 0 } = cfg;
    const isHovered = this.hoveredParam === key;
    const textCol = pal.isLight ? '#0f172a' : (selected ? '#ffffff' : color);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = '600 10.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
    const tw = ctx.measureText(text).width + 11;
    const th = 19;
    const bx = x - tw * 0.5;
    const by = y - th * 0.5;

    this.paramHitBoxes.push({ key, x: bx - 3, y: by - 3, w: tw + 6, h: th + 6 });

    if (selected || isHovered || pulseGlow > 0.1) {
      ctx.shadowColor = color;
      ctx.shadowBlur = selected ? 10 : 6;
    }

    ctx.fillStyle = selected ? pal.pillSelectedBg : pal.pillBg;
    roundRect(ctx, bx, by, tw, th, 5);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = selected && !pal.isLight ? '#ffffff' : color;
    ctx.lineWidth = selected ? 1.7 : 1.1;
    ctx.stroke();

    ctx.fillStyle = textCol;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y + 0.5);
    ctx.restore();
  }

  _drawIOBox(ctx, box, opts) {
    const pal = opts.pal || getCanvasPalette();
    ctx.save();
    if (opts.glow) {
      ctx.shadowColor = 'rgba(16, 185, 129, 0.28)';
      ctx.shadowBlur = 12;
    }
    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, box.x, box.y, box.w, box.h, 8);
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.strokeStyle = opts.borderColor;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.fillStyle = opts.valueColor;
    ctx.font = '700 14px "SF Mono", "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(opts.valueText, box.x + box.w * 0.5, box.y + box.h * 0.52);

    ctx.fillStyle = pal.axisTitle;
    ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText(opts.labelTop, box.x + box.w * 0.5, box.y - 15);
    ctx.fillStyle = pal.tickText;
    ctx.font = '500 9.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText(opts.labelSub, box.x + box.w * 0.5, box.y - 5);
    ctx.restore();
  }

  _drawActivationNode(ctx, box, cfg) {
    const { actType, zVal, borderColor, curveColor, alpha, title, pal = getCanvasPalette() } = cfg;
    ctx.save();
    ctx.globalAlpha = alpha;

    // Outer node card
    ctx.fillStyle = pal.nodeCardBg;
    roundRect(ctx, box.x, box.y, box.w, box.h, 8);
    ctx.fill();
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Inner mini-axes for the Activation Function!
    const pad = 7;
    const ix = box.x + pad;
    const iy = box.y + pad;
    const iw = box.w - pad * 2;
    const ih = box.h - pad * 2;

    const zMin = -4.5;
    const zMax = 4.5;
    const aMax = actType === 'sigmoid' ? 1.2 : 4.6;
    const toX = (z) => ix + ((z - zMin) / (zMax - zMin)) * iw;
    const toY = (a) => iy + ih - (Math.min(aMax, Math.max(0, a)) / aMax) * ih;

    // Faint origin axes inside node
    ctx.strokeStyle = pal.axisStroke;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toX(0), iy);
    ctx.lineTo(toX(0), iy + ih);
    ctx.moveTo(ix, iy + ih);
    ctx.lineTo(ix + iw, iy + ih);
    ctx.stroke();

    // Activation curve inside node!
    ctx.strokeStyle = curveColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let s = 0; s <= 28; s++) {
      const zv = zMin + (s / 28) * (zMax - zMin);
      const av = activate(zv, actType);
      const sx = toX(zv);
      const sy = toY(av);
      if (s === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Live operating point marker
    const cz = Math.max(zMin, Math.min(zMax, zVal));
    const ca = activate(cz, actType);
    const mx = toX(cz);
    const my = toY(ca);

    ctx.strokeStyle = pal.isLight ? 'rgba(217, 119, 6, 0.7)' : 'rgba(251, 191, 36, 0.65)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(mx, iy + ih);
    ctx.lineTo(mx, my);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = pal.isLight ? '#d97706' : '#fde047';
    ctx.beginPath();
    ctx.arc(mx, my, 3.4, 0, Math.PI * 2);
    ctx.fill();

    // Readout caption below node
    ctx.fillStyle = pal.tickText;
    ctx.font = '500 9.5px "SF Mono", "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(title, box.x + box.w * 0.5, box.y + box.h + 11);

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

function lerp(a, b, t) {
  return a + (b - a) * t;
}
