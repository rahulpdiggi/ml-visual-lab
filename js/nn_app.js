// Interactive Neural Network & Backpropagation Lab Controller

import {
  OPTIMAL_SOFTPLUS_PARAMS,
  OPTIMAL_RELU_PARAMS,
  OPTIMAL_SIGMOID_PARAMS,
  UNTUNED_ALL7_PARAMS,
  NN_DATASETS,
  forwardSingle,
  evaluateNN,
  stepBackprop
} from './nn_math.js';
import { NNArchitectureRenderer } from './nn_network_canvas.js';
import { NNDataCurveRenderer, NNLossRenderer } from './nn_plots_canvas.js';
import { NN_CHAPTERS } from './nn_chapters.js';

const PARAM_META = {
  b3: { label: 'Final Bias b₃', min: -2.0, max: 1.5, step: 0.01, color: '#f472b6' },
  w1: { label: 'Top Weight w₁', min: -50.0, max: 10.0, step: 0.1, color: '#38bdf8' },
  b1: { label: 'Top Bias b₁', min: -4.0, max: 6.0, step: 0.02, color: '#93c5fd' },
  w3: { label: 'Top Out w₃', min: -4.0, max: 4.0, step: 0.02, color: '#38bdf8' },
  w2: { label: 'Bot Weight w₂', min: -12.0, max: 6.0, step: 0.05, color: '#fb923c' },
  b2: { label: 'Bot Bias b₂', min: -4.0, max: 6.0, step: 0.02, color: '#fdba74' },
  w4: { label: 'Bot Out w₄', min: -4.0, max: 5.0, step: 0.02, color: '#fb923c' }
};

export class NeuralNetworkLabController {
  constructor() {
    this.isActive = false;
    this.datasetKey = 'clinical_clusters';
    this.points = NN_DATASETS.clinical_clusters.points.map((p) => ({ ...p }));

    this.chapterIdx = 0;
    this.visitedChapters = new Set([0]);
    this.actType = 'softplus';

    // Target & Smoothly Interpolated Display Parameters
    this.targetParams = { ...OPTIMAL_SOFTPLUS_PARAMS };
    this.displayParams = { ...OPTIMAL_SOFTPLUS_PARAMS };

    // Visual layer weights
    this.targetLayers = {
      blueAlpha: 0,
      blueWeightedMix: 1,
      orangeAlpha: 0,
      preBiasGhostAlpha: 0,
      greenAlpha: 0,
      residualAlpha: 0
    };
    this.displayLayers = { ...this.targetLayers };

    // Interactive state
    this.probeDose = 0.5;
    this.selectedParam = 'b3';
    this.learningRate = 0.10;
    this.backpropMode = 'b3_only'; // 'b3_only' | 'all7'
    this.isAutoPlaying = false;
    this.autoTimer = 0;
    this.backpropFlash = 0;

    this.failedModelMode = 'linear';
    this.sweepMaxDose = null;
    this.activePath = 'all';
    this.hideUnknownB3 = false;
    this.showLossPanel = true;
    this.lossView = 'curve1d';
    this.allowPointEdit = false;
    this.pointTool = 'drag';

    this.stepCount = 0;
    this.stepHistory = [];
    this.trailSquiggles = [];

    this._cacheDOM();
    this._initRenderers();
    this._buildChapterPills();
    this._bindEvents();
    this.goToChapter(0);
  }

  _cacheDOM() {
    this.els = {
      chapterPills: document.getElementById('nnChapterPills'),
      datasetSelect: document.getElementById('nnDatasetSelect'),
      actSelect: document.getElementById('nnActSelect'),
      btnToggleLoss: document.getElementById('nnBtnToggleLoss'),

      ssrReadout: document.getElementById('nnSsrReadout'),
      predReadout: document.getElementById('nnPredReadout'),

      toggleBlue: document.getElementById('nnToggleBlue'),
      toggleOrange: document.getElementById('nnToggleOrange'),
      toggleGreen: document.getElementById('nnToggleGreen'),
      toggleResiduals: document.getElementById('nnToggleResiduals'),
      toggleEditData: document.getElementById('nnToggleEditData'),

      plotCanvas: document.getElementById('nnPlotCanvas'),
      pointToolbar: document.getElementById('nnPointToolbar'),
      toolDrag: document.getElementById('nnToolDrag'),
      toolAdd: document.getElementById('nnToolAdd'),
      toolDel: document.getElementById('nnToolDel'),
      btnResetData: document.getElementById('nnBtnResetData'),

      graphCanvas: document.getElementById('nnGraphCanvas'),
      doseSliderTop: document.getElementById('nnDoseSliderTop'),
      doseReadoutTop: document.getElementById('nnDoseReadoutTop'),

      storyKicker: document.getElementById('nnStoryKicker'),
      btnPrevChapter: document.getElementById('nnBtnPrevChapter'),
      btnNextChapter: document.getElementById('nnBtnNextChapter'),
      storyTitle: document.getElementById('nnStoryTitle'),
      storyBody: document.getElementById('nnStoryBody'),
      callout: document.getElementById('nnManimCallout'),

      lossCard: document.getElementById('nnLossCard'),
      lossView1D: document.getElementById('nnLossView1D'),
      lossView3D: document.getElementById('nnLossView3D'),
      lossParamSelect: document.getElementById('nnLossParamSelect'),
      lossCanvas: document.getElementById('nnLossCanvas'),

      stepBadge: document.getElementById('nnStepBadge'),
      modeB3Btn: document.getElementById('nnModeB3'),
      modeAll7Btn: document.getElementById('nnModeAll7'),
      btnStepOnce: document.getElementById('nnBtnStepOnce'),
      btnStepFive: document.getElementById('nnBtnStepFive'),
      btnAutoPlay: document.getElementById('nnBtnAutoPlay'),
      btnResetParams: document.getElementById('nnBtnResetParams'),
      btnOptimalParams: document.getElementById('nnBtnOptimalParams'),
      arithmeticBox: document.getElementById('nnStepArithmeticBox'),

      paramChips: document.getElementById('nnParamChips'),
      activeParamLabel: document.getElementById('nnActiveParamLabel'),
      sliderActiveParam: document.getElementById('nnSliderActiveParam'),
      readoutActiveParam: document.getElementById('nnReadoutActiveParam'),

      sliderLR: document.getElementById('nnSliderLR'),
      readoutLR: document.getElementById('nnReadoutLR'),
      lrSlow: document.getElementById('nnLrSlow'),
      lrBook: document.getElementById('nnLrBook'),
      lrOvershoot: document.getElementById('nnLrOvershoot'),
      lrDiverge: document.getElementById('nnLrDiverge'),

      convBadge: document.getElementById('nnConvergenceBadge'),
      sparkCanvas: document.getElementById('nnSparklineCanvas')
    };
  }

  _initRenderers() {
    this.curveRenderer = new NNDataCurveRenderer(this.els.plotCanvas, {
      onScrubDose: (d) => {
        this.probeDose = d;
        this.els.doseSliderTop.value = d.toFixed(2);
        this.els.doseReadoutTop.textContent = d.toFixed(2);
      },
      onMovePoint: (idx, pt) => {
        this.points[idx] = pt;
        this._resetHistory();
      },
      onAddPoint: (pt) => {
        this.points.push(pt);
        this.points.sort((a, b) => a.x - b.x);
        this._resetHistory();
      },
      onDeletePoint: (idx) => {
        this.points.splice(idx, 1);
        this._resetHistory();
      }
    });

    this.archRenderer = new NNArchitectureRenderer(this.els.graphCanvas, {
      onSelectParam: (key) => {
        this.selectParam(key);
        if (!this.showLossPanel) this.setShowLossPanel(true);
      }
    });

    this.lossRenderer = new NNLossRenderer(this.els.lossCanvas, {
      onScrubParam: (key, val) => {
        this.stopAutoPlay();
        this.targetLayers.greenAlpha = 1;
        this.targetParams[key] = val;
        this.displayParams[key] = val;
        this._resetHistory();
        this._syncChips();
      }
    });

    this.sparkCtx = this.els.sparkCanvas.getContext('2d');

    const ro = new ResizeObserver(() => {
      if (this.isActive) this.resizeAll();
    });
    ro.observe(this.els.plotCanvas.parentElement);
    ro.observe(this.els.graphCanvas.parentElement);
    ro.observe(this.els.lossCanvas.parentElement);
    ro.observe(this.els.sparkCanvas.parentElement);
  }

  resizeAll() {
    this.curveRenderer.resize();
    this.archRenderer.resize();
    this.lossRenderer.resize();

    const r = this.els.sparkCanvas.parentElement.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.sparkW = r.width;
      this.sparkH = r.height;
      this.sparkDpr = dpr;
      this.els.sparkCanvas.width = Math.round(r.width * dpr);
      this.els.sparkCanvas.height = Math.round(r.height * dpr);
    }
  }

  setActive(active) {
    this.isActive = active;
    if (!active) {
      this.stopAutoPlay();
    } else {
      requestAnimationFrame(() => this.resizeAll());
    }
  }

  _buildChapterPills() {
    this.els.chapterPills.innerHTML = '';
    NN_CHAPTERS.forEach((ch, idx) => {
      const btn = document.createElement('button');
      btn.className = 'chapter-pill';
      btn.textContent = ch.shortTitle;
      btn.addEventListener('click', () => this.goToChapter(idx));
      this.els.chapterPills.appendChild(btn);
    });

    // Build 7 parameter selector chips
    this.els.paramChips.innerHTML = '';
    for (const key of ['b3', 'w3', 'w4', 'w1', 'b1', 'w2', 'b2']) {
      const b = document.createElement('button');
      b.className = 'btn-ghost-sm';
      b.style.padding = '2px 7px';
      b.style.fontSize = '10.5px';
      b.dataset.param = key;
      b.textContent = key;
      b.addEventListener('click', () => this.selectParam(key));
      this.els.paramChips.appendChild(b);
    }
  }

  selectParam(key) {
    if (!PARAM_META[key]) return;
    this.selectedParam = key;
    const meta = PARAM_META[key];
    this.els.activeParamLabel.textContent = meta.label;
    this.els.activeParamLabel.style.color = meta.color;
    this.els.sliderActiveParam.min = String(meta.min);
    this.els.sliderActiveParam.max = String(meta.max);
    this.els.sliderActiveParam.step = String(meta.step);
    this.els.sliderActiveParam.value = String(this.targetParams[key]);
    if (this.els.lossParamSelect) this.els.lossParamSelect.value = key;

    this.els.paramChips.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('highlight', b.dataset.param === key);
    });
  }

  _bindEvents() {
    this.els.btnPrevChapter.addEventListener('click', () => {
      if (this.chapterIdx > 0) this.goToChapter(this.chapterIdx - 1);
    });
    this.els.btnNextChapter.addEventListener('click', () => {
      if (this.chapterIdx < NN_CHAPTERS.length - 1) this.goToChapter(this.chapterIdx + 1);
    });

    this.els.datasetSelect.addEventListener('change', (e) => {
      const key = e.target.value;
      if (!NN_DATASETS[key]) return;
      this.datasetKey = key;
      this.points = NN_DATASETS[key].points.map((p) => ({ ...p }));
      this._resetHistory();
    });

    this.els.actSelect.addEventListener('change', (e) => {
      this.setActivationType(e.target.value, true);
    });

    this.els.btnToggleLoss.addEventListener('click', () => {
      this.setShowLossPanel(!this.showLossPanel);
    });

    // Curve toggles
    this.els.toggleBlue.addEventListener('click', () => {
      this.targetLayers.blueAlpha = this.targetLayers.blueAlpha > 0.4 ? 0 : 1;
      this.targetLayers.blueWeightedMix = 1;
      this._syncChips();
    });
    this.els.toggleOrange.addEventListener('click', () => {
      this.targetLayers.orangeAlpha = this.targetLayers.orangeAlpha > 0.4 ? 0 : 1;
      this._syncChips();
    });
    this.els.toggleGreen.addEventListener('click', () => {
      this.targetLayers.greenAlpha = this.targetLayers.greenAlpha > 0.4 ? 0 : 1;
      this._syncChips();
    });
    this.els.toggleResiduals.addEventListener('click', () => {
      this.targetLayers.greenAlpha = 1;
      this.targetLayers.residualAlpha = this.targetLayers.residualAlpha > 0.4 ? 0 : 1;
      this._syncChips();
    });
    this.els.toggleEditData.addEventListener('click', () => {
      this.allowPointEdit = !this.allowPointEdit;
      this._syncChips();
    });

    const setPtTool = (t) => {
      this.pointTool = t;
      this.els.toolDrag.classList.toggle('on', t === 'drag');
      this.els.toolAdd.classList.toggle('on', t === 'add');
      this.els.toolDel.classList.toggle('on', t === 'delete');
    };
    this.els.toolDrag.addEventListener('click', () => setPtTool('drag'));
    this.els.toolAdd.addEventListener('click', () => setPtTool('add'));
    this.els.toolDel.addEventListener('click', () => setPtTool('delete'));
    this.els.btnResetData.addEventListener('click', () => {
      this.points = NN_DATASETS[this.datasetKey].points.map((p) => ({ ...p }));
      this._resetHistory();
    });

    this.els.doseSliderTop.addEventListener('input', (e) => {
      this.probeDose = parseFloat(e.target.value);
      this.els.doseReadoutTop.textContent = this.probeDose.toFixed(2);
    });

    // Loss View Toggles
    this.els.lossView1D.addEventListener('click', () => {
      this.lossView = 'curve1d';
      this._syncChips();
    });
    this.els.lossView3D.addEventListener('click', () => {
      this.lossView = 'surface3d';
      this._syncChips();
    });
    this.els.lossParamSelect.addEventListener('change', (e) => {
      this.selectParam(e.target.value);
    });

    // Backprop Mode Switcher (b3_only vs all7)
    this.els.modeB3Btn.addEventListener('click', () => {
      this.stopAutoPlay();
      this.backpropMode = 'b3_only';
      this.selectParam('b3');
      this._syncChips();
    });
    this.els.modeAll7Btn.addEventListener('click', () => {
      this.stopAutoPlay();
      this.backpropMode = 'all7';
      this._syncChips();
    });

    // Backprop Step Buttons
    this.els.btnStepOnce.addEventListener('click', () => {
      this.stopAutoPlay();
      this.takeBackpropStep(1);
    });
    this.els.btnStepFive.addEventListener('click', () => {
      this.stopAutoPlay();
      this.takeBackpropStep(5);
    });
    this.els.btnAutoPlay.addEventListener('click', () => {
      if (this.isAutoPlaying) this.stopAutoPlay();
      else this.startAutoPlay();
    });
    this.els.btnResetParams.addEventListener('click', () => {
      this.stopAutoPlay();
      this.resetUntunedState();
    });
    this.els.btnOptimalParams.addEventListener('click', () => {
      this.stopAutoPlay();
      this.snapToOptimal();
    });

    // Active Parameter & LR Sliders
    this.els.sliderActiveParam.addEventListener('input', (e) => {
      this.stopAutoPlay();
      const val = parseFloat(e.target.value);
      this.targetParams[this.selectedParam] = val;
      this.displayParams[this.selectedParam] = val;
      this.hideUnknownB3 = false;
      this.targetLayers.greenAlpha = 1;
      this._resetHistory();
      this._syncChips();
    });

    const setLR = (v) => {
      this.learningRate = v;
      this.els.sliderLR.value = String(v);
      this._syncLRHighlights();
    };
    this.els.sliderLR.addEventListener('input', (e) => setLR(parseFloat(e.target.value)));
    this.els.lrSlow.addEventListener('click', () => setLR(0.04));
    this.els.lrBook.addEventListener('click', () => setLR(0.10));
    this.els.lrOvershoot.addEventListener('click', () => setLR(0.28));
    this.els.lrDiverge.addEventListener('click', () => setLR(0.35));

    // Sparkline rewind on click
    this.els.sparkCanvas.addEventListener('click', (e) => {
      if (this.stepHistory.length < 2) return;
      const r = this.els.sparkCanvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - r.left - 10) / Math.max(1, r.width - 20)));
      const idx = Math.round(ratio * (this.stepHistory.length - 1));
      const snap = this.stepHistory[idx];
      if (snap) {
        this.stopAutoPlay();
        this.targetParams = { ...snap.params };
        this.stepHistory = this.stepHistory.slice(0, idx + 1);
        this.stepCount = idx;
      }
    });
  }

  setActivationType(type, loadMatchingPreset = false) {
    this.actType = type;
    this.els.actSelect.value = type;
    if (loadMatchingPreset) {
      if (type === 'relu') this.targetParams = { ...OPTIMAL_RELU_PARAMS };
      else if (type === 'sigmoid') this.targetParams = { ...OPTIMAL_SIGMOID_PARAMS };
      else this.targetParams = { ...OPTIMAL_SOFTPLUS_PARAMS };
      this.targetLayers.greenAlpha = 1;
      this._resetHistory();
      this.selectParam(this.selectedParam);
    }
  }

  setShowLossPanel(visible) {
    this.showLossPanel = visible;
    this.els.lossCard.classList.toggle('collapsed', !visible);
    this.els.btnToggleLoss.classList.toggle('on', visible);
    requestAnimationFrame(() => this.resizeAll());
  }

  goToChapter(idx) {
    this.stopAutoPlay();
    this.chapterIdx = idx;
    this.visitedChapters.add(idx);
    const ch = NN_CHAPTERS[idx];
    const sc = ch.scene;

    this.els.chapterPills.querySelectorAll('.chapter-pill').forEach((p, i) => {
      p.classList.toggle('active', i === idx);
      p.classList.toggle('visited', this.visitedChapters.has(i));
    });

    this.els.btnPrevChapter.disabled = idx === 0;
    this.els.btnNextChapter.disabled = idx === NN_CHAPTERS.length - 1;
    this.els.storyKicker.textContent = ch.kicker;
    this.els.storyTitle.textContent = ch.title;
    this.els.storyBody.textContent = ch.body;

    if (sc.dataset && NN_DATASETS[sc.dataset]) {
      this.datasetKey = sc.dataset;
      this.els.datasetSelect.value = sc.dataset;
      this.points = NN_DATASETS[sc.dataset].points.map((p) => ({ ...p }));
    }

    this.actType = sc.actType || 'softplus';
    this.els.actSelect.value = this.actType;
    this.targetParams = { ...sc.params };

    this.targetLayers = {
      blueAlpha: sc.blueAlpha,
      blueWeightedMix: sc.blueWeightedMix,
      orangeAlpha: sc.orangeAlpha,
      preBiasGhostAlpha: sc.preBiasGhostAlpha,
      greenAlpha: sc.greenAlpha,
      residualAlpha: sc.residualAlpha
    };

    this.failedModelMode = sc.failedModelMode || 'none';
    this.sweepMaxDose = sc.sweepMaxDose;
    this.activePath = sc.activePath || 'all';
    this.hideUnknownB3 = Boolean(sc.hideUnknownB3);
    this.lossView = sc.lossView || 'curve1d';
    this.allowPointEdit = Boolean(sc.allowPointEdit);

    if (sc.probeDose !== undefined) {
      this.probeDose = sc.probeDose;
      this.els.doseSliderTop.value = sc.probeDose.toFixed(2);
      this.els.doseReadoutTop.textContent = sc.probeDose.toFixed(2);
    }

    if (sc.selectedParam) this.selectParam(sc.selectedParam);
    else this.selectParam(this.selectedParam);

    this.setShowLossPanel(Boolean(sc.showLossPanel));
    this._resetHistory();
    this._syncChips();
    this._renderChapterCallout();
  }

  _syncChips() {
    this.els.toggleBlue.classList.toggle('on', this.targetLayers.blueAlpha > 0.4);
    this.els.toggleOrange.classList.toggle('on', this.targetLayers.orangeAlpha > 0.4);
    this.els.toggleGreen.classList.toggle('on', this.targetLayers.greenAlpha > 0.4);
    this.els.toggleResiduals.classList.toggle('on', this.targetLayers.residualAlpha > 0.4);
    this.els.toggleEditData.classList.toggle('on', this.allowPointEdit);
    this.els.pointToolbar.classList.toggle('hidden', !this.allowPointEdit);

    this.els.lossView1D.classList.toggle('on', this.lossView === 'curve1d');
    this.els.lossView3D.classList.toggle('on', this.lossView === 'surface3d');

    this.els.modeB3Btn.classList.toggle('on', this.backpropMode === 'b3_only');
    this.els.modeAll7Btn.classList.toggle('on', this.backpropMode === 'all7');
    this._syncLRHighlights();
  }

  _syncLRHighlights() {
    const lr = this.learningRate;
    this.els.lrSlow.classList.toggle('highlight', Math.abs(lr - 0.04) < 0.015);
    this.els.lrBook.classList.toggle('highlight', Math.abs(lr - 0.10) < 0.02);
    this.els.lrOvershoot.classList.toggle('highlight', Math.abs(lr - 0.28) < 0.03);
    this.els.lrDiverge.classList.toggle('highlight', lr >= 0.33);
    this.els.readoutLR.textContent = `α = ${lr.toFixed(2)}`;
  }

  _resetHistory() {
    this.stepCount = 0;
    this.trailSquiggles = [];
    const st = evaluateNN(this.points, this.targetParams, this.actType);
    this.stepHistory = [{ params: { ...this.targetParams }, ssr: st.ssr }];
    this.els.stepBadge.textContent = 'Step 0';
  }

  resetUntunedState() {
    this.failedModelMode = 'none';
    this.hideUnknownB3 = false;
    this.targetLayers.greenAlpha = 1;
    this.targetLayers.residualAlpha = 1;
    if (this.backpropMode === 'all7') {
      this.targetParams = { ...UNTUNED_ALL7_PARAMS };
      this.targetLayers.blueAlpha = 0.55;
      this.targetLayers.orangeAlpha = 0.55;
    } else {
      this.targetParams = { ...OPTIMAL_SOFTPLUS_PARAMS, b3: 0.0 };
    }
    this.selectParam(this.selectedParam);
    this._resetHistory();
    this._syncChips();
    this.els.arithmeticBox.innerHTML =
      this.backpropMode === 'all7'
        ? `<span>Initialized all 7 untuned weights &amp; biases. Click <strong>Step Backprop</strong> to sculpt both hidden nodes!</span>`
        : `<span>Initialized Final Bias <strong style="color:#f472b6;">b₃ = 0.00</strong> (SSR = 1.05). Ready for Backprop!</span>`;
  }

  snapToOptimal() {
    this.failedModelMode = 'none';
    this.hideUnknownB3 = false;
    this.targetLayers.greenAlpha = 1;
    if (this.actType === 'relu') this.targetParams = { ...OPTIMAL_RELU_PARAMS };
    else if (this.actType === 'sigmoid') this.targetParams = { ...OPTIMAL_SIGMOID_PARAMS };
    else this.targetParams = { ...OPTIMAL_SOFTPLUS_PARAMS };
    const st = evaluateNN(this.points, this.targetParams, this.actType);
    this.stepHistory.push({ params: { ...this.targetParams }, ssr: st.ssr });
    this.selectParam(this.selectedParam);
    this._syncChips();
    this.els.arithmeticBox.innerHTML =
      `<span>TRIPLE BAM! Optimal parameters reached: <strong style="color:#34d399;">SSR = ${st.ssr.toFixed(4)}</strong></span>`;
  }

  takeBackpropStep(count = 1) {
    this.failedModelMode = 'none';
    this.hideUnknownB3 = false;
    this.sweepMaxDose = null;
    this.targetLayers.greenAlpha = 1;
    if (this.targetLayers.residualAlpha < 0.3) this.targetLayers.residualAlpha = 0.9;
    this._syncChips();

    // Trigger glowing right-to-left backpropagation wave on architecture diagram!
    this.backpropFlash = 1.0;

    let curP = { ...this.targetParams };
    let lastRes = null;

    for (let c = 0; c < count; c++) {
      this.trailSquiggles.push({ ...curP });
      if (this.trailSquiggles.length > 6) this.trailSquiggles.shift();

      lastRes = stepBackprop(this.points, curP, this.learningRate, this.backpropMode, this.actType);
      curP = lastRes.nextParams;
      this.stepCount += 1;
      this.stepHistory.push({ params: { ...curP }, ssr: lastRes.nextSSR });
      if (this.stepHistory.length > 80) this.stepHistory.shift();
    }

    this.targetParams = curP;
    this.els.stepBadge.textContent = `Step ${this.stepCount}`;

    if (lastRes) {
      const sgn = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;
      if (this.backpropMode === 'b3_only') {
        const slope = lastRes.grads.b3;
        const stepSz = -lastRes.stepB3;
        this.els.arithmeticBox.innerHTML = `
          <span>Slope <strong>${sgn(slope)}</strong> · Step <strong>${sgn(stepSz)}</strong> → <strong style="color:#f472b6;">b₃ = ${sgn(lastRes.nextParams.b3)}</strong></span>
          <span>SSR: ${lastRes.prevSSR.toFixed(3)} → <strong style="color:#34d399;">${lastRes.nextSSR.toFixed(3)}</strong></span>
        `;
      } else {
        this.els.arithmeticBox.innerHTML = `
          <span>7-Param: w₃=${sgn(curP.w3)} · w₄=${sgn(curP.w4)} · <strong style="color:#f472b6;">b₃=${sgn(curP.b3)}</strong></span>
          <span>SSR: ${lastRes.prevSSR.toFixed(3)} → <strong style="color:#34d399;">${lastRes.nextSSR.toFixed(3)}</strong></span>
        `;
      }
    }
  }

  startAutoPlay() {
    this.isAutoPlaying = true;
    this.autoTimer = 0;
    this.els.btnAutoPlay.classList.add('playing');
    this.els.btnAutoPlay.textContent = '⏸ Pause';
  }

  stopAutoPlay() {
    this.isAutoPlaying = false;
    this.els.btnAutoPlay.classList.remove('playing');
    this.els.btnAutoPlay.textContent = '▶ Auto';
  }

  // =========================================================================
  // CHAPTER CALLOUT CARDS (Matching exact book walkthroughs!)
  // =========================================================================
  _renderChapterCallout() {
    const ch = NN_CHAPTERS[this.chapterIdx];
    const box = this.els.callout;

    if (ch.calloutType === 'why_nn') {
      box.innerHTML = `
        <div class="callout-actions">
          <button id="nnActLinear" class="btn-ghost-sm highlight">1. Try Straight Line (Fails)</button>
          <button id="nnActLogistic" class="btn-ghost-sm">2. Try Logistic S-Curve (Fails)</button>
          <button id="nnActSquiggle" class="btn-step-hero" style="flex:0 1 auto; padding:7px 13px;">3. Fit NN Green Squiggle — BAM!</button>
        </div>
        <div id="nnWhyCaption" class="manim-caption">A flat line predicts ~33% effectiveness everywhere — completely missing Medium Dose!</div>
      `;
        const btn1 = document.getElementById('nnActLinear');
        const btn2 = document.getElementById('nnActLogistic');
        btn1?.addEventListener('click', () => {
          this.failedModelMode = 'linear';
          this.targetLayers.greenAlpha = 0;
          this.targetLayers.blueAlpha = 0;
          this.targetLayers.orangeAlpha = 0;
          this.targetLayers.preBiasGhostAlpha = 0;
          this.targetLayers.residualAlpha = 0;
          btn1.classList.add('highlight');
          btn2?.classList.remove('highlight');
          this._syncChips();
          document.getElementById('nnWhyCaption').textContent =
            'Linear Regression draws a straight line — it cannot go up at Medium Dose and back down at High Dose!';
        });
          btn2?.addEventListener('click', () => {
            this.failedModelMode = 'logistic';
            this.targetLayers.greenAlpha = 0;
            this.targetLayers.blueAlpha = 0;
            this.targetLayers.orangeAlpha = 0;
            this.targetLayers.preBiasGhostAlpha = 0;
            this.targetLayers.residualAlpha = 0;
            btn2.classList.add('highlight');
            btn1?.classList.remove('highlight');
            this._syncChips();
            document.getElementById('nnWhyCaption').textContent =
              'Logistic Regression fits an S-curve — it misclassifies High Doses as 100% effective!';
          });
          document.getElementById('nnActSquiggle')?.addEventListener('click', () => {
            this.failedModelMode = 'none';
            this.targetLayers.greenAlpha = 1;
            this.targetLayers.blueAlpha = 0;
            this.targetLayers.orangeAlpha = 0;
            this.targetLayers.preBiasGhostAlpha = 0;
            btn1?.classList.remove('highlight');
            btn2?.classList.remove('highlight');
            this._syncChips();
            document.getElementById('nnWhyCaption').textContent =
              'BAM!!! Combining two curved hidden nodes creates a Green Squiggle that fits Low, Medium, AND High Doses!';
          });
        } else if (ch.calloutType === 'anatomy') {
          box.innerHTML = `
        <div style="font-size:11.5px; font-weight:700; color:#e2e8f0;">COMPARE ACTIVATION SHAPES LIVE:</div>
        <div class="callout-actions">
          <button id="nnTrySoftplus" class="btn-ghost-sm highlight">SoftPlus (Smooth Squiggle)</button>
          <button id="nnTryRelu" class="btn-ghost-sm">ReLU (Bent Tent Shape!)</button>
          <button id="nnTrySigmoid" class="btn-ghost-sm">Sigmoid (S-Curves)</button>
        </div>
        <div class="manim-caption">Look inside the Blue &amp; Orange square boxes on the network diagram to see each activation shape!</div>
      `;
          document.getElementById('nnTrySoftplus')?.addEventListener('click', () => this.setActivationType('softplus', true));
          document.getElementById('nnTryRelu')?.addEventListener('click', () => this.setActivationType('relu', true));
          document.getElementById('nnTrySigmoid')?.addEventListener('click', () => this.setActivationType('sigmoid', true));
        } else if (ch.calloutType === 'top_blue') {
          box.innerHTML = `
        <div id="nnBlueMath" style="font-family:var(--font-mono); font-size:12px; color:#bae6fd;"></div>
        <div class="callout-actions">
          <button id="nnNextDoseBtn" class="btn-step-hero" style="flex:0 1 auto; padding:7px 13px;">+ Plug Next Dose (+0.2)</button>
          <button id="nnFlipBlueBtn" class="btn-ghost-sm highlight">Multiply by w₃ (−1.30) → Flip Curve!</button>
        </div>
      `;
          document.getElementById('nnNextDoseBtn')?.addEventListener('click', () => {
            const nextD = Math.min(1.0, Number(((this.sweepMaxDose ?? 0) + 0.2).toFixed(1)));
            this.sweepMaxDose = nextD;
            this.probeDose = nextD;
            this.els.doseSliderTop.value = nextD.toFixed(2);
            this.els.doseReadoutTop.textContent = nextD.toFixed(2);
          });
          document.getElementById('nnFlipBlueBtn')?.addEventListener('click', () => {
            this.sweepMaxDose = 1.0;
            this.targetLayers.blueWeightedMix = this.targetLayers.blueWeightedMix > 0.5 ? 0 : 1;
          });
        } else if (ch.calloutType === 'combine_curves') {
          box.innerHTML = `
        <div id="nnCombineMath" style="font-family:var(--font-mono); font-size:12px; color:#fde68a;"></div>
        <div class="callout-actions">
          <button id="nnAddCurvesBtn" class="btn-step-hero" style="flex:0 1 auto; padding:7px 14px;">➕ Add Blue + Orange Curves → Green Squiggle!</button>
        </div>
      `;
          document.getElementById('nnAddCurvesBtn')?.addEventListener('click', () => {
            this.activePath = 'all';
            this.sweepMaxDose = null;
            this.targetParams.b3 = 0.0;
            this.targetLayers.greenAlpha = 1;
            this.targetLayers.preBiasGhostAlpha = 0;
            this._syncChips();
          });
        } else if (ch.calloutType === 'final_bias') {
          box.innerHTML = `
        <div id="nnBiasMath" style="font-family:var(--font-mono); font-size:12px; color:#a7f3d0;"></div>
        <div class="callout-actions">
          <button id="nnApplyBiasBtn" class="btn-step-hero" style="flex:0 1 auto; padding:7px 14px;">⬇ Subtract 0.58 (Final Bias = −0.58) — DOUBLE BAM!</button>
          <button id="nnTestHalfBtn" class="btn-ghost-sm highlight">Test Dose = 0.50</button>
        </div>
      `;
          document.getElementById('nnApplyBiasBtn')?.addEventListener('click', () => {
            this.targetParams.b3 = -0.58;
            this._resetHistory();
          });
          document.getElementById('nnTestHalfBtn')?.addEventListener('click', () => {
            this.targetParams.b3 = -0.58;
            this.probeDose = 0.50;
            this.els.doseSliderTop.value = '0.50';
            this.els.doseReadoutTop.textContent = '0.50';
          });
        } else if (ch.calloutType === 'chain_rule') {
          box.innerHTML = `
        <div id="nnChainMath" style="font-family:var(--font-mono); font-size:11.5px; line-height:1.55; color:#f8fafc;"></div>
        <div class="callout-actions">
          <button id="nnTryBias0" class="btn-ghost-sm highlight">b₃ = 0.00 (Slope +3.5)</button>
          <button id="nnTryBiasNeg25" class="btn-ghost-sm">b₃ = −0.25 (Slope +2.0)</button>
          <button id="nnTryBiasNeg58" class="btn-ghost-sm">b₃ = −0.58 (Slope 0.0!)</button>
        </div>
      `;
          document.getElementById('nnTryBias0')?.addEventListener('click', () => {
            this.targetParams.b3 = 0.0;
            this._resetHistory();
          });
          document.getElementById('nnTryBiasNeg25')?.addEventListener('click', () => {
            this.targetParams.b3 = -0.25;
            this._resetHistory();
          });
          document.getElementById('nnTryBiasNeg58')?.addEventListener('click', () => {
            this.targetParams.b3 = -0.58;
            this._resetHistory();
          });
        } else if (ch.calloutType === 'step_backprop') {
          box.innerHTML = `
        <div class="callout-actions">
          <button id="nnCardStep1" class="btn-step-hero" style="flex:0 1 auto; padding:8px 15px;">⚡ Click: Next Backprop Step (+1)</button>
          <button id="nnCardTrainAll7" class="btn-ghost-sm highlight">🔥 Train ALL 7 Weights &amp; Biases!</button>
        </div>
        <div class="manim-caption">Watch golden gradient pulses flow backward from Output → Hidden Nodes on every click!</div>
      `;
          document.getElementById('nnCardStep1')?.addEventListener('click', () => {
            this.stopAutoPlay();
            this.takeBackpropStep(1);
          });
          document.getElementById('nnCardTrainAll7')?.addEventListener('click', () => {
            this.stopAutoPlay();
            this.backpropMode = 'all7';
            this.learningRate = 0.12;
            this.els.sliderLR.value = '0.12';
            this.resetUntunedState();
            this.takeBackpropStep(1);
          });
        } else {
          box.innerHTML = `
        <div class="callout-actions">
          <button id="nnAddMidPts" class="btn-ghost-sm highlight">+ Add Intermediate Doses (0.25 &amp; 0.75)</button>
          <button id="nnShow3DSurf" class="btn-ghost-sm">Orbit 3D Loss Surface SSR(w₃, b₃)</button>
        </div>
        <div class="manim-caption">Adding points at 0.25 and 0.75 constrains the in-between region — run All-7 Backprop to reshape the curve!</div>
      `;
          document.getElementById('nnAddMidPts')?.addEventListener('click', () => {
            this.points = [
              { x: 0.0, y: 0.0 },
              { x: 0.25, y: 0.35 },
              { x: 0.5, y: 1.0 },
              { x: 0.75, y: 0.35 },
              { x: 1.0, y: 0.0 }
            ];
            this.backpropMode = 'all7';
            this._resetHistory();
            this._syncChips();
          });
          document.getElementById('nnShow3DSurf')?.addEventListener('click', () => {
            this.setShowLossPanel(true);
            this.lossView = 'surface3d';
            this._syncChips();
          });
        }
      }

  _updateCalloutLiveMath(evalStats) {
        const ch = NN_CHAPTERS[this.chapterIdx];
        const fwd = forwardSingle(this.probeDose, this.displayParams, this.actType);

        if(ch.calloutType === 'top_blue') {
        const el = document.getElementById('nnBlueMath');
        if (el) {
          const flipped = this.displayLayers.blueWeightedMix > 0.5;
          el.textContent = flipped
            ? `Dose=${this.probeDose.toFixed(2)} → SoftPlus(${fwd.z1.toFixed(2)})=${fwd.a1.toFixed(2)} × (${this.displayParams.w3.toFixed(2)}) = ${fwd.blue.toFixed(2)}`
            : `Dose=${this.probeDose.toFixed(2)} → z₁=(${this.probeDose.toFixed(1)}×${this.displayParams.w1.toFixed(1)})+${this.displayParams.b1.toFixed(2)} = ${fwd.z1.toFixed(2)} → SoftPlus = ${fwd.a1.toFixed(2)}`;
        }
      } else if (ch.calloutType === 'combine_curves') {
        const el = document.getElementById('nnCombineMath');
        if (el) {
          el.textContent = `At Dose=${this.probeDose.toFixed(2)}: Orange (${fwd.orange.toFixed(2)}) + Blue (${fwd.blue.toFixed(2)}) = ${fwd.preBiasSum.toFixed(2)}`;
        }
      } else if (ch.calloutType === 'final_bias') {
        const el = document.getElementById('nnBiasMath');
        if (el) {
          el.textContent = `At Dose=${this.probeDose.toFixed(2)}: Pre-Bias (${fwd.preBiasSum.toFixed(2)}) + b₃ (${this.displayParams.b3.toFixed(2)}) = Predicted ŷ = ${fwd.yHat.toFixed(2)}`;
        }
      } else if (ch.calloutType === 'chain_rule') {
        const el = document.getElementById('nnChainMath');
        if (el && evalStats.details.length >= 3) {
          const d = evalStats.details;
          el.innerHTML =
            `SSR = (${d[0].y} − ${d[0].yHat.toFixed(2)})² + (${d[1].y} − ${d[1].yHat.toFixed(2)})² + (${d[2].y} − ${d[2].yHat.toFixed(2)})² = <strong style="color:#f472b6;">${evalStats.ssr.toFixed(2)}</strong><br/>` +
            `d(SSR)/d(b₃) = −2(${d[0].err.toFixed(2)}) − 2(${d[1].err.toFixed(2)}) − 2(${d[2].err.toFixed(2)}) = <strong style="color:#38bdf8;">${evalStats.grads.b3 >= 0 ? '+' : ''}${evalStats.grads.b3.toFixed(2)}</strong>`;
        }
      }
    }

    // =========================================================================
    // 60FPS UPDATE & RENDER
    // =========================================================================
    tick(dt, timeSec) {
      if (!this.isActive) return;

      if (this.isAutoPlaying) {
        this.autoTimer += dt;
        if (this.autoTimer >= 0.34) {
          this.autoTimer = 0;
          const curEval = evaluateNN(this.points, this.targetParams, this.actType);
          if (curEval.ssr < 0.0012 && this.learningRate < 0.32) {
            this.stopAutoPlay();
          } else {
            this.takeBackpropStep(1);
          }
        }
      }

      // Decay backpropagation visual signal wave from right (1.0) to left (0.0)
      if (this.backpropFlash > 0) {
        this.backpropFlash = Math.max(0, this.backpropFlash - dt * 1.85);
      }

      const ease = 1 - Math.exp(-11.0 * dt);
      for (const k of Object.keys(this.targetParams)) {
        this.displayParams[k] += (this.targetParams[k] - this.displayParams[k]) * ease;
      }
      for (const k of Object.keys(this.targetLayers)) {
        this.displayLayers[k] += (this.targetLayers[k] - this.displayLayers[k]) * ease;
        if (Math.abs(this.targetLayers[k] - this.displayLayers[k]) < 0.004) {
          this.displayLayers[k] = this.targetLayers[k];
        }
      }

      const evalStats = evaluateNN(this.points, this.displayParams, this.actType);
      const fwdProbe = forwardSingle(this.probeDose, this.displayParams, this.actType);

      // Topbar & Dock Readouts
      this.els.ssrReadout.innerHTML = `SSR = <span class="val-b">${evalStats.ssr.toFixed(3)}</span>`;
      this.els.predReadout.innerHTML = `Dose ${this.probeDose.toFixed(2)} → ŷ = <span class="val-r2">${fwdProbe.yHat.toFixed(2)}</span>`;

      const curSelVal = this.displayParams[this.selectedParam];
      const curSelGrad = evalStats.grads[this.selectedParam] ?? 0;
      if (document.activeElement !== this.els.sliderActiveParam) {
        this.els.sliderActiveParam.value = String(curSelVal.toFixed(2));
      }
      this.els.readoutActiveParam.textContent = `${curSelVal.toFixed(2)} (∂:${curSelGrad.toFixed(2)})`;

      if (evalStats.ssr < 0.01 && this.displayLayers.greenAlpha > 0.5) {
        this.els.convBadge.textContent = '★ BAM! Fit Converged';
        this.els.convBadge.classList.add('converged');
      } else {
        this.els.convBadge.textContent = `SSR = ${evalStats.ssr.toFixed(3)}`;
        this.els.convBadge.classList.remove('converged');
      }

      this._updateCalloutLiveMath(evalStats);

      // 1. Render Top Data & Curve Decomposition Canvas
      this.curveRenderer.render({
        points: this.points,
        params: this.displayParams,
        actType: this.actType,
        probeDose: this.probeDose,
        blueAlpha: this.displayLayers.blueAlpha,
        blueWeightedMix: this.displayLayers.blueWeightedMix,
        orangeAlpha: this.displayLayers.orangeAlpha,
        preBiasGhostAlpha: this.displayLayers.preBiasGhostAlpha,
        greenAlpha: this.displayLayers.greenAlpha,
        residualAlpha: this.displayLayers.residualAlpha,
        failedModelMode: this.failedModelMode,
        sweepMaxDose: this.sweepMaxDose,
        allowPointEdit: this.allowPointEdit,
        pointTool: this.pointTool,
        trailSquiggles: this.trailSquiggles,
        dt
      });

      // 2. Render Live Interactive Neural Network Diagram Canvas
      this.archRenderer.render({
        params: this.displayParams,
        actType: this.actType,
        probeDose: this.probeDose,
        selectedParam: this.selectedParam,
        activePath: this.activePath,
        hideUnknownB3: this.hideUnknownB3,
        grads: evalStats.grads,
        backpropFlash: this.backpropFlash,
        backpropMode: this.backpropMode,
        time: timeSec
      });

      // 3. Render SSR Loss Landscape (when open)
      if (this.showLossPanel) {
        this.lossRenderer.render({
          points: this.points,
          params: this.displayParams,
          actType: this.actType,
          selectedParam: this.selectedParam,
          evalStats,
          stepHistory: this.stepHistory,
          viewMode: this.lossView
        });
      }

      // 4. Render SSR History Sparkline
      this._renderSparkline();
    }

    _renderSparkline() {
      const ctx = this.sparkCtx;
      if (!ctx || !this.sparkW) return;
      const w = this.sparkW;
      const h = this.sparkH;

      ctx.save();
      ctx.scale(this.sparkDpr, this.sparkDpr);
      ctx.clearRect(0, 0, w, h);

      if (this.stepHistory.length < 2) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.6)';
        ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('Click "Step Backprop" to plot SSR descent', w * 0.5, h * 0.5);
        ctx.restore();
        return;
      }

      let maxS = 0.2;
      for (const s of this.stepHistory) if (s.ssr > maxS) maxS = s.ssr;
      const n = this.stepHistory.length;
      const tx = (i) => 10 + (i / (n - 1)) * (w - 20);
      const ty = (sv) => h - 10 - (Math.min(maxS, sv) / maxS) * (h - 20);

      ctx.strokeStyle = '#ec4899';
      ctx.lineWidth = 2;
      ctx.beginPath();
      this.stepHistory.forEach((s, i) => (i === 0 ? ctx.moveTo(tx(i), ty(s.ssr)) : ctx.lineTo(tx(i), ty(s.ssr))));
      ctx.stroke();

      for (let i = 0; i < n; i++) {
        ctx.fillStyle = i === n - 1 ? '#34d399' : '#f9a8d4';
        ctx.beginPath();
        ctx.arc(tx(i), ty(this.stepHistory[i].ssr), i === n - 1 ? 3.5 : 2.1, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }
