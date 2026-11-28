// Main Interactive Application Controller & 60fps Smooth Spring-Animation Loop

import { DATASETS, computeOLS, evaluateModel, computeGradientStep } from './math.js';
import { Scatter2DRenderer } from './scatter2d.js';
import { LossLandscapeRenderer } from './surface3d.js';
import { CHAPTERS } from './chapters.js';
import { NeuralNetworkLabController } from './nn_app.js';
import { ModelEvalLabController } from './eval_app.js';
import { RegularizationLabController } from './reg_app.js';
import { getTheme, toggleTheme, getCanvasPalette } from './theme.js';

class LinearRegressionLabApp {
  constructor() {
    this.activeModule = 'lr'; // 'lr' | 'nn' | 'eval' | 'reg'
    // Current dataset & editable points clone
    this.currentDatasetKey = 'exam';
    this.dataset = DATASETS.exam;
    this.points = this.dataset.points.map((p) => ({ ...p }));

    // Chapter state
    this.currentChapterIdx = 0;
    this.visitedChapters = new Set([0]);

    // Target vs Smoothly Animated Display Parameters
    this.targetM = this.dataset.initialGuess.m;
    this.targetB = this.dataset.initialGuess.b;
    this.displayM = this.targetM;
    this.displayB = this.targetB;

    // Hyperparameters & modes
    this.learningRate = 0.20;
    this.scaledGD = true;
    this.isAutoPlaying = false;
    this.autoStepTimer = 0;
    this.predictX = 6.5;

    // Animated visual layer weights (0..1)
    this.targetLayers = {
      lineAlpha: 0,
      residualAlpha: 0,
      squareAlpha: 0,
      anatomyAlpha: 0,
      optimalGhostAlpha: 0,
      predictAlpha: 0
    };
    this.displayLayers = { ...this.targetLayers };

    // Flags
    this.highlightSignedPair = false;
    this.showAllSquareFill = true;
    this.showLandscape = true;
    this.landscapeView = 'surface3d';
    this.show3DSlices = false;
    this.allowPointEdit = false;
    this.pointTool = 'drag'; // 'drag' | 'add' | 'delete'

    // Step-by-step history
    this.stepCount = 0;
    this.lastStepDetail = null;
    this.stepHistory = [];
    this.trailLines = [];

    this._cacheDOM();
    this._initRenderers();
    this._buildChapterPills();
    this._bindEvents();

    // Instantiate Neural Network, Model Evaluation & Regularization Tab Controllers
    this.nnLab = new NeuralNetworkLabController();
    this.evalLab = new ModelEvalLabController();
    this.regLab = new RegularizationLabController();
    this._bindModuleTabSwitcher();
    this._bindThemeToggle();

    // Load Chapter 1 cleanly
    this.goToChapter(0);

    // Start 60fps loop
    this.lastFrameTime = performance.now();
    requestAnimationFrame((t) => this._tick(t));
  }

  _bindModuleTabSwitcher() {
    const tabLR = document.getElementById('tabLinearBtn');
    const tabNN = document.getElementById('tabNeuralBtn');
    const tabEval = document.getElementById('tabEvalBtn');
    const tabReg = document.getElementById('tabRegBtn');
    const lrHeader = document.getElementById('lrHeaderGroup');
    const nnHeader = document.getElementById('nnHeaderGroup');
    const evalHeader = document.getElementById('evalHeaderGroup');
    const regHeader = document.getElementById('regHeaderGroup');
    const lrMain = document.getElementById('lrMainView');
    const nnMain = document.getElementById('nnMainView');
    const evalMain = document.getElementById('evalMainView');
    const regMain = document.getElementById('regMainView');

    const switchModule = (mod) => {
      this.activeModule = mod;
      const isLR = mod === 'lr';
      const isNN = mod === 'nn';
      const isEval = mod === 'eval';
      const isReg = mod === 'reg';
      if (!isLR) this.stopAutoPlay();

      tabLR.classList.toggle('active-lr', isLR);
      tabLR.setAttribute('aria-selected', String(isLR));
      tabNN.classList.toggle('active-nn', isNN);
      tabNN.setAttribute('aria-selected', String(isNN));
      tabEval.classList.toggle('active-eval', isEval);
      tabEval.setAttribute('aria-selected', String(isEval));
      tabReg.classList.toggle('active-reg', isReg);
      tabReg.setAttribute('aria-selected', String(isReg));

      lrHeader.classList.toggle('tab-view-hidden', !isLR);
      nnHeader.classList.toggle('tab-view-hidden', !isNN);
      evalHeader.classList.toggle('tab-view-hidden', !isEval);
      regHeader.classList.toggle('tab-view-hidden', !isReg);

      lrMain.classList.toggle('tab-view-hidden', !isLR);
      nnMain.classList.toggle('tab-view-hidden', !isNN);
      evalMain.classList.toggle('tab-view-hidden', !isEval);
      regMain.classList.toggle('tab-view-hidden', !isReg);

      this.nnLab.setActive(isNN);
      this.evalLab.setActive(isEval);
      this.regLab.setActive(isReg);
      if (isLR) {
        requestAnimationFrame(() => {
          this.scatter2D.resize();
          this.landscape3D.resize();
          this._resizeSparkline();
        });
      }
    };

    tabLR.addEventListener('click', () => {
      switchModule('lr');
      history.replaceState(null, '', '#linear-regression');
    });
    tabNN.addEventListener('click', () => {
      switchModule('nn');
      history.replaceState(null, '', '#neural-networks');
    });
    tabEval.addEventListener('click', () => {
      switchModule('eval');
      history.replaceState(null, '', '#model-evaluation');
    });
    tabReg.addEventListener('click', () => {
      switchModule('reg');
      history.replaceState(null, '', '#regularization');
    });
    this.switchModule = switchModule;

    const hash = window.location.hash;
    if (hash === '#neural-networks' || hash === '#nn') {
      switchModule('nn');
    } else if (hash === '#model-evaluation' || hash === '#eval') {
      switchModule('eval');
    } else if (hash === '#regularization' || hash === '#reg') {
      switchModule('reg');
    }
  }

  _bindThemeToggle() {
    const syncBtns = (theme) => {
      document.querySelectorAll('.js-theme-toggle').forEach((btn) => {
        btn.textContent = theme === 'light' ? '🌙 Dark' : '☀️ Light';
      });
    };
    syncBtns(getTheme());
    document.querySelectorAll('.js-theme-toggle').forEach((btn) => {
      btn.addEventListener('click', () => {
        syncBtns(toggleTheme());
      });
    });
  }

  _cacheDOM() {
    this.els = {
      chapterPills: document.getElementById('chapterPills'),
      datasetSelect: document.getElementById('datasetSelect'),
      btnToggle3DPanel: document.getElementById('btnToggle3DPanel'),

      eqReadout: document.getElementById('eqReadout'),
      mseReadout: document.getElementById('mseReadout'),
      r2Readout: document.getElementById('r2Readout'),

      toggleLine: document.getElementById('toggleLine'),
      toggleAnatomy: document.getElementById('toggleAnatomy'),
      toggleResiduals: document.getElementById('toggleResiduals'),
      toggleSquares: document.getElementById('toggleSquares'),
      toggleOptimal: document.getElementById('toggleOptimal'),
      toggleEditPoints: document.getElementById('toggleEditPoints'),

      scatterCanvas: document.getElementById('scatterCanvas'),
      pointEditToolbar: document.getElementById('pointEditToolbar'),
      toolDragPoint: document.getElementById('toolDragPoint'),
      toolAddPoint: document.getElementById('toolAddPoint'),
      toolDeletePoint: document.getElementById('toolDeletePoint'),
      btnResetDataset: document.getElementById('btnResetDataset'),

      storyKicker: document.getElementById('storyKicker'),
      btnPrevChapter: document.getElementById('btnPrevChapter'),
      btnNextChapter: document.getElementById('btnNextChapter'),
      storyTitle: document.getElementById('storyTitle'),
      storyBody: document.getElementById('storyBody'),
      manimCallout: document.getElementById('manimCallout'),

      landscapeCard: document.getElementById('landscapeCard'),
      viewSurface3D: document.getElementById('viewSurface3D'),
      viewContour2D: document.getElementById('viewContour2D'),
      viewSlices1D: document.getElementById('viewSlices1D'),
      toggle3DSlices: document.getElementById('toggle3DSlices'),
      landscapeCanvas: document.getElementById('landscapeCanvas'),

      stepCounterBadge: document.getElementById('stepCounterBadge'),
      btnStepOnce: document.getElementById('btnStepOnce'),
      btnStepFive: document.getElementById('btnStepFive'),
      btnAutoPlay: document.getElementById('btnAutoPlay'),
      btnResetGuess: document.getElementById('btnResetGuess'),
      btnSnapOLS: document.getElementById('btnSnapOLS'),
      stepArithmeticBox: document.getElementById('stepArithmeticBox'),

      lrSlow: document.getElementById('lrSlow'),
      lrBalanced: document.getElementById('lrBalanced'),
      lrOvershoot: document.getElementById('lrOvershoot'),
      lrDiverge: document.getElementById('lrDiverge'),
      toggleScaledGD: document.getElementById('toggleScaledGD'),

      sliderM: document.getElementById('sliderM'),
      readoutM: document.getElementById('readoutM'),
      sliderB: document.getElementById('sliderB'),
      readoutB: document.getElementById('readoutB'),
      sliderLR: document.getElementById('sliderLR'),
      readoutLR: document.getElementById('readoutLR'),

      convergenceBadge: document.getElementById('convergenceBadge'),
      sparklineCanvas: document.getElementById('sparklineCanvas')
    };
  }

  _initRenderers() {
    this.scatter2D = new Scatter2DRenderer(this.els.scatterCanvas, {
      onDirectLineChange: (newM, newB) => {
        this.stopAutoPlay();
        this.targetM = newM;
        this.targetB = newB;
        this.displayM = newM;
        this.displayB = newB;
        this._resetStepHistoryToCurrent();
        this._refreshCalloutLiveValues();
      },
      onMovePoint: (idx, newPt) => {
        this.points[idx] = newPt;
        if (CHAPTERS[this.currentChapterIdx].id === 8 && this.stepCount === 0) {
          // Smoothly track OLS if user already snapped to best fit in Chapter 8
          const ols = computeOLS(this.points);
          this.targetM = ols.m;
          this.targetB = ols.b;
        }
        this._resetStepHistoryToCurrent();
      },
      onAddPoint: (pt) => {
        this.points.push(pt);
        this._resetStepHistoryToCurrent();
      },
      onDeletePoint: (idx) => {
        if (this.points.length > 2) {
          this.points.splice(idx, 1);
          this._resetStepHistoryToCurrent();
        }
      },
      onPredictXChange: (newX) => {
        this.predictX = newX;
        this._refreshCalloutLiveValues();
      },
      onHoverPoint: () => {
        this._refreshCalloutLiveValues();
      }
    });

    this.landscape3D = new LossLandscapeRenderer(this.els.landscapeCanvas, {
      onSelectParams: (newM, newB) => {
        this.stopAutoPlay();
        this.targetLayers.lineAlpha = 1;
        this.targetM = newM;
        this.targetB = newB;
        this._resetStepHistoryToCurrent();
        this._syncLayerChips();
      }
    });

    this.sparkCtx = this.els.sparklineCanvas.getContext('2d');

    const ro = new ResizeObserver(() => {
      this.scatter2D.resize();
      this.landscape3D.resize();
      this._resizeSparkline();
    });
    ro.observe(this.els.scatterCanvas.parentElement);
    ro.observe(this.els.landscapeCanvas.parentElement);
    ro.observe(this.els.sparklineCanvas.parentElement);
    this._resizeSparkline();
  }

  _resizeSparkline() {
    const rect = this.els.sparklineCanvas.parentElement.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.sparkW = rect.width;
    this.sparkH = rect.height;
    this.sparkDpr = dpr;
    this.els.sparklineCanvas.width = Math.round(rect.width * dpr);
    this.els.sparklineCanvas.height = Math.round(rect.height * dpr);
  }

  _buildChapterPills() {
    this.els.chapterPills.innerHTML = '';
    CHAPTERS.forEach((ch, idx) => {
      const btn = document.createElement('button');
      btn.className = 'chapter-pill';
      btn.textContent = ch.shortTitle;
      btn.addEventListener('click', () => this.goToChapter(idx));
      this.els.chapterPills.appendChild(btn);
    });
  }

  _bindEvents() {
    // Chapter prev/next
    this.els.btnPrevChapter.addEventListener('click', () => {
      if (this.currentChapterIdx > 0) this.goToChapter(this.currentChapterIdx - 1);
    });
    this.els.btnNextChapter.addEventListener('click', () => {
      if (this.currentChapterIdx < CHAPTERS.length - 1) {
        this.goToChapter(this.currentChapterIdx + 1);
      }
    });

    // Dataset selector
    this.els.datasetSelect.addEventListener('change', (e) => {
      this.loadDataset(e.target.value);
    });

    // Toggle 3D Panel anytime
    this.els.btnToggle3DPanel.addEventListener('click', () => {
      this.setShowLandscape(!this.showLandscape);
    });

    // 2D Layer toggles
    this.els.toggleLine.addEventListener('click', () => {
      this.targetLayers.lineAlpha = this.targetLayers.lineAlpha > 0.5 ? 0 : 1;
      this._syncLayerChips();
    });
    this.els.toggleAnatomy.addEventListener('click', () => {
      if (this.targetLayers.lineAlpha < 0.5) this.targetLayers.lineAlpha = 1;
      this.targetLayers.anatomyAlpha = this.targetLayers.anatomyAlpha > 0.5 ? 0 : 1;
      this._syncLayerChips();
    });
    this.els.toggleResiduals.addEventListener('click', () => {
      if (this.targetLayers.lineAlpha < 0.5) this.targetLayers.lineAlpha = 1;
      this.targetLayers.residualAlpha = this.targetLayers.residualAlpha > 0.5 ? 0 : 1;
      this._syncLayerChips();
    });
    this.els.toggleSquares.addEventListener('click', () => {
      if (this.targetLayers.lineAlpha < 0.5) this.targetLayers.lineAlpha = 1;
      const next = this.targetLayers.squareAlpha > 0.5 ? 0 : 1;
      this.targetLayers.squareAlpha = next;
      if (next > 0.5) this.targetLayers.residualAlpha = 1;
      this._syncLayerChips();
    });
    this.els.toggleOptimal.addEventListener('click', () => {
      this.targetLayers.optimalGhostAlpha = this.targetLayers.optimalGhostAlpha > 0.2 ? 0 : 0.85;
      this._syncLayerChips();
    });
    this.els.toggleEditPoints.addEventListener('click', () => {
      this.allowPointEdit = !this.allowPointEdit;
      this._syncLayerChips();
    });

    // Point edit sub-toolbar
    const setPointTool = (tool) => {
      this.pointTool = tool;
      this.els.toolDragPoint.classList.toggle('on', tool === 'drag');
      this.els.toolAddPoint.classList.toggle('on', tool === 'add');
      this.els.toolDeletePoint.classList.toggle('on', tool === 'delete');
    };
    this.els.toolDragPoint.addEventListener('click', () => setPointTool('drag'));
    this.els.toolAddPoint.addEventListener('click', () => setPointTool('add'));
    this.els.toolDeletePoint.addEventListener('click', () => setPointTool('delete'));
    this.els.btnResetDataset.addEventListener('click', () => {
      this.points = this.dataset.points.map((p) => ({ ...p }));
      this._resetStepHistoryToCurrent();
    });

    // 3D Landscape View Modes
    const setLandscapeMode = (mode) => {
      this.landscapeView = mode;
      this.els.viewSurface3D.classList.toggle('on', mode === 'surface3d');
      this.els.viewContour2D.classList.toggle('on', mode === 'contour');
      this.els.viewSlices1D.classList.toggle('on', mode === 'slices');
    };
    this.els.viewSurface3D.addEventListener('click', () => setLandscapeMode('surface3d'));
    this.els.viewContour2D.addEventListener('click', () => setLandscapeMode('contour'));
    this.els.viewSlices1D.addEventListener('click', () => setLandscapeMode('slices'));
    this.els.toggle3DSlices.addEventListener('click', () => {
      this.show3DSlices = !this.show3DSlices;
      this.els.toggle3DSlices.classList.toggle('on', this.show3DSlices);
    });

    // Gradient Descent Stepper Controls!
    this.els.btnStepOnce.addEventListener('click', () => {
      this.stopAutoPlay();
      this.takeGradientStep(1);
    });
    this.els.btnStepFive.addEventListener('click', () => {
      this.stopAutoPlay();
      this.takeGradientStep(5);
    });
    this.els.btnAutoPlay.addEventListener('click', () => {
      if (this.isAutoPlaying) this.stopAutoPlay();
      else this.startAutoPlay();
    });
    this.els.btnResetGuess.addEventListener('click', () => {
      this.stopAutoPlay();
      this.resetToStartingGuess();
    });
    this.els.btnSnapOLS.addEventListener('click', () => {
      this.stopAutoPlay();
      const ols = computeOLS(this.points);
      this.targetLayers.lineAlpha = 1;
      this.targetM = ols.m;
      this.targetB = ols.b;
      this.stepHistory.push({ m: ols.m, b: ols.b, mse: ols.mse });
      this.els.stepArithmeticBox.innerHTML =
        `<span>Snapped to exact Ordinary Least Squares minimum: <strong class="val-m">m* = ${ols.m.toFixed(2)}</strong>, <strong class="val-b">b* = ${ols.b.toFixed(1)}</strong>, <strong class="val-j">J* = ${ols.mse.toFixed(2)}</strong></span>`;
      this._syncLayerChips();
    });

    // Sliders
    this.els.sliderM.addEventListener('input', (e) => {
      this.stopAutoPlay();
      this.targetLayers.lineAlpha = 1;
      this.targetM = parseFloat(e.target.value);
      this.displayM = this.targetM;
      this._resetStepHistoryToCurrent();
      this._syncLayerChips();
    });
    this.els.sliderB.addEventListener('input', (e) => {
      this.stopAutoPlay();
      this.targetLayers.lineAlpha = 1;
      this.targetB = parseFloat(e.target.value);
      this.displayB = this.targetB;
      this._resetStepHistoryToCurrent();
      this._syncLayerChips();
    });
    this.els.sliderLR.addEventListener('input', (e) => {
      this.learningRate = parseFloat(e.target.value);
      this._updateLRPresetHighlight();
    });

    // LR Presets
    const applyLRPreset = (lrVal) => {
      this.learningRate = lrVal;
      this.els.sliderLR.value = String(lrVal);
      this._updateLRPresetHighlight();
    };
    this.els.lrSlow.addEventListener('click', () => applyLRPreset(0.07));
    this.els.lrBalanced.addEventListener('click', () => applyLRPreset(0.20));
    this.els.lrOvershoot.addEventListener('click', () => applyLRPreset(0.84));
    this.els.lrDiverge.addEventListener('click', () => applyLRPreset(1.03));

    this.els.toggleScaledGD.addEventListener('click', () => {
      this.scaledGD = !this.scaledGD;
      this.els.toggleScaledGD.classList.toggle('on', this.scaledGD);
      this.els.toggleScaledGD.textContent = this.scaledGD ? 'Scaled GD' : 'Raw GD';
    });

    // Click on Loss History Sparkline to inspect/rewind to any step!
    this.els.sparklineCanvas.addEventListener('click', (e) => {
      if (this.stepHistory.length < 2) return;
      const rect = this.els.sparklineCanvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - 12) / Math.max(1, rect.width - 24)));
      const idx = Math.round(ratio * (this.stepHistory.length - 1));
      const snap = this.stepHistory[idx];
      if (snap) {
        this.stopAutoPlay();
        this.targetM = snap.m;
        this.targetB = snap.b;
        this.stepHistory = this.stepHistory.slice(0, idx + 1);
        this.stepCount = idx;
      }
    });

    // Keyboard shortcuts ('s' -> +1 step, '[' / ']' -> prev/next chapter)
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (this.activeModule === 'nn') {
        if (e.key === 's' || e.key === 'S') {
          e.preventDefault();
          this.nnLab.stopAutoPlay();
          this.nnLab.takeBackpropStep(1);
        } else if (e.key === ']') {
          if (this.nnLab.chapterIdx < 7) this.nnLab.goToChapter(this.nnLab.chapterIdx + 1);
        } else if (e.key === '[') {
          if (this.nnLab.chapterIdx > 0) this.nnLab.goToChapter(this.nnLab.chapterIdx - 1);
        }
        return;
      }
      if (this.activeModule === 'eval') {
        if (e.key === 's' || e.key === 'S') {
          e.preventDefault();
          this.evalLab.stopAutoSweep();
          this.evalLab.stepNextCanonicalThreshold();
        } else if (e.key === ']') {
          if (this.evalLab.chapterIdx < 7) this.evalLab.goToChapter(this.evalLab.chapterIdx + 1);
        } else if (e.key === '[') {
          if (this.evalLab.chapterIdx > 0) this.evalLab.goToChapter(this.evalLab.chapterIdx - 1);
        }
        return;
      }
      if (this.activeModule === 'reg') {
        if (e.key === 's' || e.key === 'S') {
          e.preventDefault();
          this.regLab.stopAutoStep();
          this.regLab.takeGDStep(1);
        } else if (e.key === ']') {
          if (this.regLab.chapterIdx < 7) this.regLab.goToChapter(this.regLab.chapterIdx + 1);
        } else if (e.key === '[') {
          if (this.regLab.chapterIdx > 0) this.regLab.goToChapter(this.regLab.chapterIdx - 1);
        }
        return;
      }
      if (e.key === 's' || e.key === 'S') {
        e.preventDefault();
        this.stopAutoPlay();
        this.takeGradientStep(1);
      } else if (e.key === ']') {
        if (this.currentChapterIdx < CHAPTERS.length - 1) this.goToChapter(this.currentChapterIdx + 1);
      } else if (e.key === '[') {
        if (this.currentChapterIdx > 0) this.goToChapter(this.currentChapterIdx - 1);
      }
    });
  }

  loadDataset(key) {
    if (!DATASETS[key]) return;
    this.stopAutoPlay();
    this.currentDatasetKey = key;
    this.dataset = DATASETS[key];
    this.points = this.dataset.points.map((p) => ({ ...p }));
    this.targetM = this.dataset.initialGuess.m;
    this.targetB = this.dataset.initialGuess.b;
    this._resetStepHistoryToCurrent();
    this._renderChapterCallout();
  }

  setShowLandscape(visible) {
    this.showLandscape = visible;
    this.els.landscapeCard.classList.toggle('collapsed', !visible);
    this.els.btnToggle3DPanel.classList.toggle('on', visible);
    if (visible) {
      requestAnimationFrame(() => {
        this.landscape3D.resize();
        this.scatter2D.resize();
      });
    } else {
      requestAnimationFrame(() => this.scatter2D.resize());
    }
  }

  goToChapter(idx) {
    this.stopAutoPlay();
    this.currentChapterIdx = idx;
    this.visitedChapters.add(idx);
    const ch = CHAPTERS[idx];
    const sc = ch.scene;

    // Update chapter pill states
    const pills = this.els.chapterPills.querySelectorAll('.chapter-pill');
    pills.forEach((p, i) => {
      p.classList.toggle('active', i === idx);
      p.classList.toggle('visited', this.visitedChapters.has(i));
    });

    this.els.btnPrevChapter.disabled = idx === 0;
    this.els.btnNextChapter.disabled = idx === CHAPTERS.length - 1;
    this.els.storyKicker.textContent = ch.kicker;
    this.els.storyTitle.textContent = ch.title;
    this.els.storyBody.textContent = ch.body;

    // Smoothly transition target layer alphas
    this.targetLayers = {
      lineAlpha: sc.lineAlpha,
      residualAlpha: sc.residualAlpha,
      squareAlpha: sc.squareAlpha,
      anatomyAlpha: sc.anatomyAlpha,
      optimalGhostAlpha: sc.optimalGhostAlpha,
      predictAlpha: sc.predictAlpha
    };

    this.highlightSignedPair = Boolean(sc.highlightSignedPair);
    this.showAllSquareFill = true;
    this.allowPointEdit = Boolean(sc.allowPointEdit);
    this.show3DSlices = Boolean(sc.showSlices);
    this.els.toggle3DSlices.classList.toggle('on', this.show3DSlices);

    if (sc.landscapeView) {
      this.landscapeView = sc.landscapeView;
      this.els.viewSurface3D.classList.toggle('on', sc.landscapeView === 'surface3d');
      this.els.viewContour2D.classList.toggle('on', sc.landscapeView === 'contour');
      this.els.viewSlices1D.classList.toggle('on', sc.landscapeView === 'slices');
    }

    if (sc.camera) {
      this.landscape3D.setCameraPreset(sc.camera.azimuth, sc.camera.elevation);
    }

    this.setShowLandscape(Boolean(sc.showLandscape));

    if (sc.snapToOLS) {
      const ols = computeOLS(this.points);
      this.targetM = ols.m;
      this.targetB = ols.b;
    } else if (sc.presetParams && this.currentDatasetKey === 'exam') {
      this.targetM = sc.presetParams.m;
      this.targetB = sc.presetParams.b;
    }

    this._resetStepHistoryToCurrent();
    this._syncLayerChips();
    this._renderChapterCallout();
  }

  _syncLayerChips() {
    this.els.toggleLine.classList.toggle('on', this.targetLayers.lineAlpha > 0.5);
    this.els.toggleAnatomy.classList.toggle('on', this.targetLayers.anatomyAlpha > 0.5);
    this.els.toggleResiduals.classList.toggle('on', this.targetLayers.residualAlpha > 0.5);
    this.els.toggleSquares.classList.toggle('on', this.targetLayers.squareAlpha > 0.5);
    this.els.toggleOptimal.classList.toggle('on', this.targetLayers.optimalGhostAlpha > 0.2);
    this.els.toggleEditPoints.classList.toggle('on', this.allowPointEdit);
    this.els.pointEditToolbar.classList.toggle('hidden', !this.allowPointEdit);
  }

  _resetStepHistoryToCurrent() {
    this.stepCount = 0;
    this.lastStepDetail = null;
    this.trailLines = [];
    const stats = evaluateModel(this.points, this.targetM, this.targetB);
    this.stepHistory = [{ m: this.targetM, b: this.targetB, mse: stats.mse }];
    this.els.stepCounterBadge.textContent = 'Step 0';
  }

  resetToStartingGuess() {
    const ch = CHAPTERS[this.currentChapterIdx];
    if (ch.scene.presetParams && this.currentDatasetKey === 'exam' && ch.id >= 5) {
      this.targetM = ch.scene.presetParams.m;
      this.targetB = ch.scene.presetParams.b;
    } else {
      this.targetM = 1.55;
      this.targetB = 31.0;
    }
    this.targetLayers.lineAlpha = 1;
    this._resetStepHistoryToCurrent();
    this._syncLayerChips();
    this.els.stepArithmeticBox.innerHTML =
      `<span>Reset to starting guess <strong class="val-m">m = ${this.targetM.toFixed(2)}</strong>, <strong class="val-b">b = ${this.targetB.toFixed(1)}</strong>. Ready to step!</span>`;
  }

  takeGradientStep(count = 1) {
    // Ensure line & helpful visual layers are visible when user starts stepping!
    this.targetLayers.lineAlpha = 1;
    if (this.targetLayers.residualAlpha < 0.3 && CHAPTERS[this.currentChapterIdx].id !== 2) {
      this.targetLayers.residualAlpha = 0.85;
    }
    this._syncLayerChips();

    let curM = this.targetM;
    let curB = this.targetB;
    let lastStep = null;

    for (let c = 0; c < count; c++) {
      // Save ghost trail line on 2D plot (keep last 6 lines)
      this.trailLines.push({ m: curM, b: curB });
      if (this.trailLines.length > 6) this.trailLines.shift();

      const stepRes = computeGradientStep(
        this.points,
        curM,
        curB,
        this.learningRate,
        this.scaledGD
      );
      curM = stepRes.nextM;
      curB = stepRes.nextB;
      lastStep = stepRes;
      this.stepCount += 1;
      this.stepHistory.push({ m: curM, b: curB, mse: stepRes.nextMSE });
      if (this.stepHistory.length > 80) this.stepHistory.shift();
    }

    this.targetM = curM;
    this.targetB = curB;
    this.lastStepDetail = lastStep;

    this.els.stepCounterBadge.textContent = `Step ${this.stepCount}`;
    if (lastStep) {
      const pctChange =
        lastStep.prevMSE > 1e-6
          ? (((lastStep.nextMSE - lastStep.prevMSE) / lastStep.prevMSE) * 100).toFixed(1)
          : '0.0';
      const improved = lastStep.nextMSE <= lastStep.prevMSE;
      const deltaBadge = improved
        ? `<span style="color:#34d399;">▼${Math.abs(Number(pctChange))}%</span>`
        : `<span style="color:#fb7185;">▲+${pctChange}%</span>`;

      this.els.stepArithmeticBox.innerHTML = `
        <span>
          <strong class="val-m">m</strong>: ${lastStep.prevM.toFixed(2)}→<strong class="val-m">${lastStep.nextM.toFixed(2)}</strong>
          &nbsp;·&nbsp;
          <strong class="val-b">b</strong>: ${lastStep.prevB.toFixed(1)}→<strong class="val-b">${lastStep.nextB.toFixed(1)}</strong>
        </span>
        <span>
          J: ${lastStep.prevMSE.toFixed(1)} → <strong class="val-j">${lastStep.nextMSE.toFixed(1)}</strong> ${deltaBadge}
        </span>
      `;
    }

    this._refreshCalloutLiveValues();
  }

  startAutoPlay() {
    this.isAutoPlaying = true;
    this.autoStepTimer = 0;
    this.els.btnAutoPlay.classList.add('playing');
    this.els.btnAutoPlay.textContent = '⏸ Pause';
  }

  stopAutoPlay() {
    this.isAutoPlaying = false;
    this.els.btnAutoPlay.classList.remove('playing');
    this.els.btnAutoPlay.textContent = '▶ Auto';
  }

  _updateLRPresetHighlight() {
    const lr = this.learningRate;
    this.els.lrSlow.classList.toggle('highlight', Math.abs(lr - 0.07) < 0.025);
    this.els.lrBalanced.classList.toggle('highlight', Math.abs(lr - 0.20) < 0.04);
    this.els.lrOvershoot.classList.toggle('highlight', Math.abs(lr - 0.84) < 0.05);
    this.els.lrDiverge.classList.toggle('highlight', lr >= 0.96);

    let regime = 'Smooth';
    if (lr < 0.12) regime = 'Slow Steps';
    else if (lr < 0.58) regime = 'Smooth';
    else if (lr < 0.95) regime = 'Zig-Zag';
    else regime = 'Diverging!';
    this.els.readoutLR.textContent = `α = ${lr.toFixed(2)} (${regime})`;
  }

  // =========================================================================
  // CHAPTER-SPECIFIC LIVE INTERACTIVE MANIM CALLOUT CARDS
  // =========================================================================
  _renderChapterCallout() {
    const ch = CHAPTERS[this.currentChapterIdx];
    const box = this.els.manimCallout;

    if (ch.calloutType === 'intro') {
      box.innerHTML = `
        <div class="manim-big-row">
          <span class="manim-stat-white" style="font-size:16px;">Goal: Find <span class="val-m">m</span> and <span class="val-b">b</span> so ŷ = <span class="val-m">m</span>x + <span class="val-b">b</span> fits all ${this.points.length} observations.</span>
        </div>
        <div class="manim-caption">Hover any glowing white point on the chart to inspect its actual (x, y) coordinates.</div>
        <div class="callout-actions">
          <button id="actRevealLine" class="btn-step-hero" style="flex:0 1 auto; padding:8px 14px;">✨ Draw Candidate Line</button>
          <button id="actPreviewPred" class="btn-ghost-sm">Test Prediction at x = 6.5 hrs</button>
        </div>
      `;
      document.getElementById('actRevealLine')?.addEventListener('click', () => {
        this.targetLayers.lineAlpha = 1;
        this._syncLayerChips();
      });
      document.getElementById('actPreviewPred')?.addEventListener('click', () => {
        this.targetLayers.lineAlpha = 1;
        this.targetLayers.predictAlpha = 1;
        this.predictX = 6.5;
        this._syncLayerChips();
      });
    } else if (ch.calloutType === 'anatomy') {
      box.innerHTML = `
        <div class="manim-big-row">
          <span>ŷ = <strong id="calM" class="val-m">${this.targetM.toFixed(2)}</strong> · x + <strong id="calB" class="val-b">${this.targetB.toFixed(1)}</strong></span>
        </div>
        <div class="manim-caption">Click the experiments below — or grab and drag the line directly on the graph!</div>
        <div class="callout-actions">
          <button id="actDemoIntercept" class="btn-ghost-sm highlight">↕ Shift Intercept b</button>
          <button id="actDemoSlope" class="btn-ghost-sm highlight">↗ Tilt Slope m</button>
        </div>
      `;
      document.getElementById('actDemoIntercept')?.addEventListener('click', () => {
        this.targetB = this.targetB > 56 ? 42.0 : 64.0;
        this._resetStepHistoryToCurrent();
      });
      document.getElementById('actDemoSlope')?.addEventListener('click', () => {
        this.targetM = this.targetM > 5.0 ? 2.1 : 6.4;
        this._resetStepHistoryToCurrent();
      });
    } else if (ch.calloutType === 'signed_errors') {
      box.innerHTML = `
        <div style="font-size:11.5px; font-weight:700; letter-spacing:0.08em; color:var(--text-primary);">SIGNED ERRORS (eᵢ = yᵢ − ŷᵢ)</div>
        <div class="manim-big-row">
          <span id="calPosEx" class="manim-stat-amber">+10.0</span>
          <span id="calNegEx" class="manim-stat-blue">−10.0</span>
          <span id="calCancelEq" class="manim-stat-white">+10.0 − 10.0 = 0</span>
        </div>
        <div id="calSignedSummary" class="manim-caption">Both predictions are wrong — yet opposite signs cancel out!</div>
        <div class="callout-actions">
          <button id="actZeroSumTrap" class="btn-ghost-sm highlight">⚠️ Demo Flat Line Where ∑ eᵢ = 0</button>
          <button id="actRestorePair" class="btn-ghost-sm">Reset +10 / −10 Pair</button>
        </div>
      `;
      document.getElementById('actZeroSumTrap')?.addEventListener('click', () => {
        const ols = computeOLS(this.points);
        // Any horizontal line at mean(y) has exact signed error sum = 0!
        this.targetM = 0.0;
        this.targetB = ols.meanY;
        this._resetStepHistoryToCurrent();
      });
      document.getElementById('actRestorePair')?.addEventListener('click', () => {
        this.targetM = 2.9;
        this.targetB = 55.5;
        this._resetStepHistoryToCurrent();
      });
    } else if (ch.calloutType === 'squared_errors') {
      box.innerHTML = `
        <div style="font-size:11.5px; font-weight:700; letter-spacing:0.08em; color:var(--text-primary);">SQUARE EACH ERROR (eᵢ²)</div>
        <div class="manim-big-row" style="gap: 14px;">
          <span id="calSqPos" class="manim-stat-amber" style="font-size:20px;">(+10.0)² = 100</span>
          <span id="calSqNeg" class="manim-stat-blue" style="font-size:20px;">(−10.0)² = 100</span>
        </div>
        <div id="calMseFormula" class="manim-caption">Mean Squared Error J = average area of all ${this.points.length} squares.</div>
        <div class="callout-actions">
          <button id="actToggleAllSq" class="btn-ghost-sm highlight">Toggle: All Squares vs. Featured Pair</button>
        </div>
      `;
      document.getElementById('actToggleAllSq')?.addEventListener('click', () => {
        this.showAllSquareFill = !this.showAllSquareFill;
      });
    } else if (ch.calloutType === 'landscape') {
      box.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; gap:14px; font-family:var(--font-mono); font-size:13px; font-weight:600;">
          <span class="val-m">m · SLOPE</span>
          <span class="val-b">b · INTERCEPT</span>
          <span class="val-j">J · MEAN SQUARED ERROR</span>
        </div>
        <div class="manim-caption">Drag the 3D surface below to orbit, or click anywhere on the blue bowl to move the white orb (m, b)!</div>
      `;
    } else if (ch.calloutType === 'gradients') {
      box.innerHTML = `
        <div style="font-family:var(--font-mono); font-size:12.5px; display:flex; flex-direction:column; gap:4px;">
          <div>∂J/∂m = (−2/N) ∑ xᵢ(yᵢ − ŷᵢ) = <strong id="calGradM" class="val-m">0.0</strong></div>
          <div>∂J/∂b = (−2/N) ∑ (yᵢ − ŷᵢ) &nbsp;&nbsp;= <strong id="calGradB" class="val-b">0.0</strong></div>
        </div>
        <div class="callout-actions">
          <button id="actShow3DBowlWithSlices" class="btn-ghost-sm highlight">View on 3D Bowl</button>
          <button id="actShow1DSlices" class="btn-ghost-sm">View 1D Tangent Curves</button>
        </div>
      `;
      document.getElementById('actShow3DBowlWithSlices')?.addEventListener('click', () => {
        this.landscapeView = 'surface3d';
        this.show3DSlices = true;
        this.els.viewSurface3D.classList.add('on');
        this.els.viewSlices1D.classList.remove('on');
        this.els.viewContour2D.classList.remove('on');
        this.els.toggle3DSlices.classList.add('on');
      });
      document.getElementById('actShow1DSlices')?.addEventListener('click', () => {
        this.landscapeView = 'slices';
        this.els.viewSlices1D.classList.add('on');
        this.els.viewSurface3D.classList.remove('on');
        this.els.viewContour2D.classList.remove('on');
      });
    } else if (ch.calloutType === 'descent') {
      box.innerHTML = `
        <div class="callout-actions" style="align-items:center;">
          <button id="actCardStep1" class="btn-step-hero" style="padding:9px 16px;">⚡ Click: Next Step (+1)</button>
          <button id="actCardReset" class="btn-ghost-sm">Restart Climb</button>
          <button id="actCardZigZag" class="btn-ghost-sm">Try Zig-Zag α</button>
        </div>
        <div id="calDescentStatus" class="manim-caption">Follow the local slope downhill step by step until ∂J/∂m ≈ 0 and ∂J/∂b ≈ 0!</div>
      `;
      document.getElementById('actCardStep1')?.addEventListener('click', () => {
        this.stopAutoPlay();
        this.takeGradientStep(1);
      });
      document.getElementById('actCardReset')?.addEventListener('click', () => {
        this.stopAutoPlay();
        this.resetToStartingGuess();
      });
      document.getElementById('actCardZigZag')?.addEventListener('click', () => {
        this.stopAutoPlay();
        this.learningRate = 0.84;
        this.els.sliderLR.value = '0.84';
        this._updateLRPresetHighlight();
        this.resetToStartingGuess();
        this.takeGradientStep(1);
      });
    } else if (ch.calloutType === 'sandbox') {
      box.innerHTML = `
        <div class="slider-row" style="grid-template-columns: 118px 1fr 140px;">
          <span class="slider-label" style="color:var(--accent-cyan);">Predict at x</span>
          <input id="sliderPredictX" type="range" min="${this.dataset.xDomain[0]}" max="${this.dataset.xDomain[1]}" step="0.1" value="${this.predictX}" />
          <span id="calPredictOut" class="slider-readout" style="color:var(--text-primary); font-weight:700;">ŷ = --</span>
        </div>
        <div class="manim-caption">Use the <strong>Points: Drag / + Add / − Delete</strong> toolbar on the plot, then click <strong>Step (+1 Click)</strong> to re-fit!</div>
      `;
      document.getElementById('sliderPredictX')?.addEventListener('input', (e) => {
        this.predictX = parseFloat(e.target.value);
      });
    }

    this._refreshCalloutLiveValues();
  }

  _refreshCalloutLiveValues() {
    const ch = CHAPTERS[this.currentChapterIdx];
    const stats = evaluateModel(this.points, this.displayM, this.displayB);

    if (ch.calloutType === 'anatomy') {
      const elM = document.getElementById('calM');
      const elB = document.getElementById('calB');
      if (elM) elM.textContent = this.displayM.toFixed(2);
      if (elB) elB.textContent = this.displayB.toFixed(1);
    } else if (ch.calloutType === 'signed_errors') {
      // Find top positive & negative residual or hovered
      let posErr = 0;
      let negErr = 0;
      for (const r of stats.residuals) {
        if (r.err > posErr) posErr = r.err;
        if (r.err < negErr) negErr = r.err;
      }
      // In Exam dataset at m=2.9, b=55.5, student #12 has +10.0 and student #2 has -10.0!
      const p12 = stats.residuals[11];
      const p2 = stats.residuals[1];
      if (this.currentDatasetKey === 'exam' && p12 && p2 && p12.err > 0 && p2.err < 0) {
        posErr = p12.err;
        negErr = p2.err;
      }

      const elPos = document.getElementById('calPosEx');
      const elNeg = document.getElementById('calNegEx');
      const elEq = document.getElementById('calCancelEq');
      const elSum = document.getElementById('calSignedSummary');

      if (elPos) elPos.textContent = `+${posErr.toFixed(1)}`;
      if (elNeg) elNeg.textContent = `−${Math.abs(negErr).toFixed(1)}`;
      if (elEq) {
        const pairSum = posErr + negErr;
        elEq.textContent = `+${posErr.toFixed(1)} − ${Math.abs(negErr).toFixed(1)} = ${pairSum >= 0 ? '' : '−'}${Math.abs(pairSum).toFixed(1)}`;
      }
      if (elSum) {
        elSum.textContent = `Total Signed Sum ∑ eᵢ = ${stats.signedSum.toFixed(1)}   vs.  Sum of Magnitudes ∑ |eᵢ| = ${stats.absSum.toFixed(1)}`;
      }
    } else if (ch.calloutType === 'squared_errors') {
      const p12 = stats.residuals[11];
      const p2 = stats.residuals[1];
      const posErr = p12 && p12.err > 0 ? p12.err : 10;
      const negErr = p2 && p2.err < 0 ? p2.err : -10;
      const elSqPos = document.getElementById('calSqPos');
      const elSqNeg = document.getElementById('calSqNeg');
      const elMseF = document.getElementById('calMseFormula');
      if (elSqPos) elSqPos.textContent = `(+${posErr.toFixed(1)})² = ${(posErr * posErr).toFixed(0)}`;
      if (elSqNeg) elSqNeg.textContent = `(−${Math.abs(negErr).toFixed(1)})² = ${(negErr * negErr).toFixed(0)}`;
      if (elMseF) {
        elMseF.textContent = `Total Squared Sum ∑ eᵢ² = ${(stats.mse * this.points.length).toFixed(0)}  →  MSE J = ${(stats.mse * this.points.length).toFixed(0)} / ${this.points.length} = ${stats.mse.toFixed(2)}`;
      }
    } else if (ch.calloutType === 'gradients') {
      const gm = document.getElementById('calGradM');
      const gb = document.getElementById('calGradB');
      if (gm) gm.textContent = stats.dJdm.toFixed(2);
      if (gb) gb.textContent = stats.dJdb.toFixed(2);
    } else if (ch.calloutType === 'sandbox') {
      const out = document.getElementById('calPredictOut');
      const sl = document.getElementById('sliderPredictX');
      if (sl && Math.abs(parseFloat(sl.value) - this.predictX) > 0.05) {
        sl.value = String(this.predictX.toFixed(1));
      }
      if (out) {
        const yHat = this.displayM * this.predictX + this.displayB;
        out.textContent = `x=${this.predictX.toFixed(1)} → ŷ=${yHat.toFixed(1)}`;
      }
    }
  }

  // =========================================================================
  // MAIN 60FPS ANIMATION & RENDERING LOOP
  // =========================================================================
  _tick(now) {
    const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;
    const timeSec = now * 0.001;

    if (this.activeModule === 'nn') {
      this.nnLab.tick(dt, timeSec);
      requestAnimationFrame((t) => this._tick(t));
      return;
    }

    if (this.activeModule === 'eval') {
      this.evalLab.tick(dt, timeSec);
      requestAnimationFrame((t) => this._tick(t));
      return;
    }

    if (this.activeModule === 'reg') {
      this.regLab.tick(dt, timeSec);
      requestAnimationFrame((t) => this._tick(t));
      return;
    }

    // Auto-play Gradient Descent stepper
    if (this.isAutoPlaying) {
      this.autoStepTimer += dt;
      if (this.autoStepTimer >= 0.34) {
        this.autoStepTimer = 0;
        const ols = computeOLS(this.points);
        const curStats = evaluateModel(this.points, this.targetM, this.targetB);
        if (Math.abs(curStats.mse - ols.mse) < 0.015 && this.learningRate < 0.95) {
          this.stopAutoPlay();
        } else {
          this.takeGradientStep(1);
        }
      }
    }

    // Frame-rate independent smooth exponential spring interpolation
    const paramEase = 1 - Math.exp(-11.5 * dt);
    const layerEase = 1 - Math.exp(-9.0 * dt);

    this.displayM += (this.targetM - this.displayM) * paramEase;
    this.displayB += (this.targetB - this.displayB) * paramEase;

    for (const k of Object.keys(this.targetLayers)) {
      this.displayLayers[k] += (this.targetLayers[k] - this.displayLayers[k]) * layerEase;
      if (Math.abs(this.targetLayers[k] - this.displayLayers[k]) < 0.004) {
        this.displayLayers[k] = this.targetLayers[k];
      }
    }

    // Evaluate live mathematical state
    const ols = computeOLS(this.points);
    const evalStats = evaluateModel(this.points, this.displayM, this.displayB);

    // Update Top Bar & Sliders Readouts
    this._updateHUD(evalStats, ols);
    this._refreshCalloutLiveValues();

    // 1. Render 2D Scatter & Geometry Canvas
    this.scatter2D.render({
      dataset: this.dataset,
      points: this.points,
      m: this.displayM,
      b: this.displayB,
      ols,
      evalStats,
      xDomain: this.dataset.xDomain,
      yDomain: this.dataset.yDomain,
      lineAlpha: this.displayLayers.lineAlpha,
      residualAlpha: this.displayLayers.residualAlpha,
      squareAlpha: this.displayLayers.squareAlpha,
      anatomyAlpha: this.displayLayers.anatomyAlpha,
      optimalGhostAlpha: this.displayLayers.optimalGhostAlpha,
      predictAlpha: this.displayLayers.predictAlpha,
      predictX: this.predictX,
      highlightSignedPair: this.highlightSignedPair,
      showAllSquareFill: this.showAllSquareFill,
      allowPointEdit: this.allowPointEdit,
      pointTool: this.pointTool,
      allowLineDrag: true,
      trailLines: this.trailLines,
      time: timeSec
    });

    // 2. Render 3D MSE Loss Landscape / 2D Contour / 1D Slices Canvas (when visible)
    if (this.showLandscape) {
      this.landscape3D.render({
        points: this.points,
        m: this.displayM,
        b: this.displayB,
        ols,
        evalStats,
        stepHistory: this.stepHistory,
        viewMode: this.landscapeView,
        showSlices: this.show3DSlices,
        showGradientVec: true,
        time: timeSec
      });
    }

    // 3. Render Loss Convergence Sparkline
    this._renderSparkline(ols);

    requestAnimationFrame((t) => this._tick(t));
  }

  _updateHUD(evalStats, ols) {
    const bSign = this.displayB >= 0 ? '+' : '−';
    this.els.eqReadout.innerHTML = `ŷ = <span class="val-m">${this.displayM.toFixed(2)}</span>x ${bSign} <span class="val-b">${Math.abs(this.displayB).toFixed(1)}</span>`;
    this.els.mseReadout.innerHTML = `MSE J = <span class="val-j">${evalStats.mse.toFixed(2)}</span>`;
    this.els.r2Readout.innerHTML = `R² = <span class="val-r2">${Math.max(-9.99, evalStats.r2).toFixed(3)}</span>`;

    // Sync sliders when not actively being dragged by pointer
    if (document.activeElement !== this.els.sliderM) {
      this.els.sliderM.value = String(this.displayM.toFixed(2));
    }
    if (document.activeElement !== this.els.sliderB) {
      this.els.sliderB.value = String(this.displayB.toFixed(1));
    }

    this.els.readoutM.textContent = `${this.displayM.toFixed(2)} (∂J:${evalStats.dJdm.toFixed(0)})`;
    this.els.readoutB.textContent = `${this.displayB.toFixed(1)} (∂J:${evalStats.dJdb.toFixed(0)})`;

    const excess = Math.max(0, evalStats.mse - ols.mse);
    if (excess < 0.25 && this.displayLayers.lineAlpha > 0.5) {
      this.els.convergenceBadge.textContent = '★ Optimal Fit';
      this.els.convergenceBadge.classList.add('converged');
    } else {
      this.els.convergenceBadge.textContent = `ΔJ = +${excess.toFixed(1)} above min`;
      this.els.convergenceBadge.classList.remove('converged');
    }
  }

  _renderSparkline(ols) {
    const ctx = this.sparkCtx;
    if (!ctx || !this.sparkW) return;
    const w = this.sparkW;
    const h = this.sparkH;

    ctx.save();
    ctx.scale(this.sparkDpr, this.sparkDpr);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 12, r: 12, t: 10, b: 12 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);

    // Optimal baseline dashed gold line
    ctx.strokeStyle = 'rgba(245, 182, 91, 0.45)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t + ph);
    ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.stepHistory.length < 2) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.6)';
      ctx.font = '500 11px "SF Mono", "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Click "Step (+1)" to plot J(m, b) descent curve', w * 0.5, h * 0.46);
      ctx.restore();
      return;
    }

    let maxJ = ols.mse + 10;
    for (const st of this.stepHistory) {
      if (st.mse > maxJ) maxJ = st.mse;
    }

    const n = this.stepHistory.length;
    const toX = (i) => pad.l + (i / (n - 1)) * pw;
    const toY = (j) => pad.t + ph - ((j - ols.mse) / Math.max(1, maxJ - ols.mse)) * ph;

    // Area fill under curve
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.32)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

    ctx.beginPath();
    ctx.moveTo(toX(0), pad.t + ph);
    for (let i = 0; i < n; i++) {
      ctx.lineTo(toX(i), toY(this.stepHistory[i].mse));
    }
    ctx.lineTo(toX(n - 1), pad.t + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Crisp curve
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const sx = toX(i);
      const sy = toY(this.stepHistory[i].mse);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Step dots
    for (let i = 0; i < n; i++) {
      const sx = toX(i);
      const sy = toY(this.stepHistory[i].mse);
      ctx.fillStyle = i === n - 1 ? '#f5b65b' : '#bae6fd';
      ctx.beginPath();
      ctx.arc(sx, sy, i === n - 1 ? 3.6 : 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.app = new LinearRegressionLabApp();
});
