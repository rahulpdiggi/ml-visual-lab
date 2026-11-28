// Main Interactive Controller for Tab 3: Assessing Model Performance (Confusion Matrix, ROC, AUC & PR)

import {
  MATRIX_PRESETS,
  TROLL2_BALANCED_9,
  TROLL2_IMBALANCED_204,
  CANONICAL_THRESHOLDS,
  computeMetricsFromCounts,
  classifyAtThreshold,
  computeCurvesAndAUC
} from './eval_math.js';
import { EvalThresholdCanvasRenderer, ConfusionMatrixView } from './eval_left_views.js';
import { EvalROCCanvasRenderer, EvalMetricBarsRenderer } from './eval_roc_canvas.js';
import { EVAL_CHAPTERS } from './eval_chapters.js';

export class ModelEvalLabController {
  constructor() {
    this.isActive = false;
    this.chapterIdx = 0;
    this.visitedChapters = new Set([0]);

    // Modes & state
    this.topCanvasMode = 'cv_split'; // 'cv_split' | 'logistic_threshold'
    this.datasetMode = 'balanced';   // 'balanced' | 'imbalanced'
    this.activeCVModel = 'nb';       // 'nb' | 'lr'

    this.matrixSource = 'preset';    // 'preset' | 'live_threshold'
    this.presetCounts = { ...MATRIX_PRESETS.heart_nb_easy };
    this.matrixMode = '2x2';         // '2x2' | '3x3' | 'compare'
    this.comparePair = {
      left: MATRIX_PRESETS.heart_nb_metrics,
      right: MATRIX_PRESETS.heart_lr_metrics
    };
    this.flippedOrientation = false;
    this.spotlightMetric = null;     // 'sensitivity' | 'specificity' | 'precision' | 'fpr' | null
    this.spotlightTriggeredByCell = null;
    this.editableCells = false;

    this.targetThreshold = 0.50;
    this.displayThreshold = 0.50;
    this.thresholdStepIdx = 5;
    this.revealedCount = null;
    this.rightViewMode = 'roc';      // 'roc' | 'auc_compare' | 'pr'
    this.showAUCShapes = false;
    this.selectedShapeLabel = null;
    this.showSweetSpots = false;

    this.isAutoSweeping = false;
    this.autoTimer = 0;

    this._cacheDOM();
    this._initRenderers();
    this._buildPills();
    this._bindEvents();
    this.goToChapter(0);
  }

  _cacheDOM() {
    this.els = {
      chapterPills: document.getElementById('evalChapterPills'),
      scenarioSelect: document.getElementById('evalScenarioSelect'),

      topSummary: document.getElementById('evalTopSummary'),
      btnViewSplit: document.getElementById('evalBtnViewSplit'),
      btnViewThresh: document.getElementById('evalBtnViewThresh'),
      probCanvas: document.getElementById('evalProbCanvas'),

      matrixTitle: document.getElementById('evalMatrixTitle'),
      btnEditCells: document.getElementById('evalBtnEditCells'),
      btnFlipAxes: document.getElementById('evalBtnFlipAxes'),
      btnCompare: document.getElementById('evalBtnCompare'),
      btnToggle3x3: document.getElementById('evalBtnToggle3x3'),
      matrixHost: document.getElementById('evalMatrixHost'),

      storyKicker: document.getElementById('evalStoryKicker'),
      btnPrev: document.getElementById('evalBtnPrevChapter'),
      btnNext: document.getElementById('evalBtnNextChapter'),
      storyTitle: document.getElementById('evalStoryTitle'),
      storyBody: document.getElementById('evalStoryBody'),
      callout: document.getElementById('evalManimCallout'),

      curveViewROC: document.getElementById('evalViewROC'),
      curveViewAUC: document.getElementById('evalViewAUC'),
      curveViewShapes: document.getElementById('evalViewShapes'),
      curveViewPR: document.getElementById('evalViewPR'),
      curveCanvas: document.getElementById('evalCurveCanvas'),

      stepBadge: document.getElementById('evalStepBadge'),
      btnNextThresh: document.getElementById('evalBtnNextThresh'),
      btnAutoSweep: document.getElementById('evalBtnAutoSweep'),
      btnThresh50: document.getElementById('evalBtnThresh50'),
      btnThreshStrict: document.getElementById('evalBtnThreshStrict'),
      btnThreshCatchAll: document.getElementById('evalBtnThreshCatchAll'),
      inspectorLine: document.getElementById('evalInspectorLine'),

      spotSens: document.getElementById('evalSpotSens'),
      spotSpec: document.getElementById('evalSpotSpec'),
      spotPrec: document.getElementById('evalSpotPrec'),
      spotFPR: document.getElementById('evalSpotFPR'),
      sliderThreshold: document.getElementById('evalSliderThreshold'),
      readoutThreshold: document.getElementById('evalReadoutThreshold'),

      aucBadge: document.getElementById('evalAucBadge'),
      barsCanvas: document.getElementById('evalBarsCanvas')
    };
  }

  _getHeartPresetsForCurrentChapter() {
    if (this.chapterIdx <= 1) {
      return {
        nb: MATRIX_PRESETS.heart_nb_easy,
        lr: MATRIX_PRESETS.heart_lr_easy
      };
    }
    return {
      nb: MATRIX_PRESETS.heart_nb_metrics,
      lr: MATRIX_PRESETS.heart_lr_metrics
    };
  }

  selectHeartModel(modelKey) {
    this.stopAutoSweep();
    this.activeCVModel = modelKey === 'lr' ? 'lr' : 'nb';
    this.topCanvasMode = 'cv_split';
    this.matrixSource = 'preset';
    this.matrixMode = '2x2';
    const pair = this._getHeartPresetsForCurrentChapter();
    this.presetCounts = { ...(this.activeCVModel === 'lr' ? pair.lr : pair.nb) };
    this.els.stepBadge.textContent = this.activeCVModel === 'lr' ? 'Logistic Reg.' : 'Naive Bayes';
    this._syncChips();
  }

  _initRenderers() {
    this.threshRenderer = new EvalThresholdCanvasRenderer(this.els.probCanvas, {
      onThresholdChange: (val) => {
        this.stopAutoSweep();
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.targetThreshold = val;
        this.displayThreshold = val;
        if (this.revealedCount !== null) this.revealedCount = null;
        this._syncNearestCanonicalIdx(val);
        this.els.stepBadge.textContent = `Thresh ${val.toFixed(2)}`;
        this._syncChips();
      },
      onSelectCVModel: (modelKey) => {
        this.selectHeartModel(modelKey);
      }
    });

    this.matrixView = new ConfusionMatrixView(this.els.matrixHost, {
      onAdjustCell: (key, delta) => {
        this.stopAutoSweep();
        if (this.matrixSource === 'live_threshold') {
          const samples = this.datasetMode === 'imbalanced' ? TROLL2_IMBALANCED_204 : TROLL2_BALANCED_9;
          const cur = classifyAtThreshold(samples, this.displayThreshold);
          this.presetCounts = {
            name: 'Custom Edited Matrix (Troll 2)',
            isTrollCustom: true,
            tp: cur.tp,
            fn: cur.fn,
            fp: cur.fp,
            tn: cur.tn
          };
          this.matrixSource = 'preset';
        } else {
          this.presetCounts = {
            ...this.presetCounts,
            name: `${(this.presetCounts.name || 'Confusion Matrix').replace(/ \(Edited\)$/, '')} (Edited)`
          };
        }
        this.presetCounts[key] = Math.max(0, (this.presetCounts[key] ?? 0) + delta);
        this.els.stepBadge.textContent = 'Custom Counts';
        this._syncChips();
      },
      onClickCell: (key) => {
        if (key === 'tp') {
          if (this.spotlightMetric !== 'sensitivity' && this.spotlightMetric !== 'precision') {
            this.spotlightMetric = 'sensitivity';
          } else if (this.spotlightMetric === 'sensitivity') {
            this.spotlightMetric = 'precision';
          } else {
            this.spotlightMetric = null;
          }
          this.spotlightTriggeredByCell = 'tp';
        } else if (key === 'fn') {
          if (this.spotlightMetric !== 'sensitivity' || this.spotlightTriggeredByCell !== 'fn') {
            this.spotlightMetric = 'sensitivity';
            this.spotlightTriggeredByCell = 'fn';
          } else {
            this.spotlightMetric = null;
            this.spotlightTriggeredByCell = null;
          }
        } else if (key === 'tn') {
          if (this.spotlightMetric !== 'specificity' || this.spotlightTriggeredByCell !== 'tn') {
            this.spotlightMetric = 'specificity';
            this.spotlightTriggeredByCell = 'tn';
          } else {
            this.spotlightMetric = null;
            this.spotlightTriggeredByCell = null;
          }
        } else if (key === 'fp') {
          if (this.spotlightMetric !== 'fpr' && this.spotlightMetric !== 'precision') {
            this.spotlightMetric = 'fpr';
          } else if (this.spotlightMetric === 'fpr') {
            this.spotlightMetric = 'precision';
          } else {
            this.spotlightMetric = null;
          }
          this.spotlightTriggeredByCell = 'fp';
        }
        this.matrixMode = '2x2';
        this._syncChips();
      },
      onSelectCompareModel: (modelObj, side) => {
        this.stopAutoSweep();
        this.activeCVModel = side === 'right' ? 'lr' : 'nb';
        this.matrixSource = 'preset';
        this.matrixMode = '2x2';
        this.presetCounts = { ...modelObj };
        this.els.stepBadge.textContent = this.activeCVModel === 'lr' ? 'Logistic Reg.' : 'Naive Bayes';
        this._syncChips();
      }
    });

    this.rocRenderer = new EvalROCCanvasRenderer(this.els.curveCanvas, {
      onSelectThreshold: (tVal) => {
        this.stopAutoSweep();
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.targetThreshold = tVal;

        const cIdx = CANONICAL_THRESHOLDS.findIndex((ct) => Math.abs(ct - tVal) < 1e-4);
        if (cIdx >= 0 && this.datasetMode === 'balanced') {
          if (this.revealedCount === null) {
            this.thresholdStepIdx = cIdx;
          }
          this.els.stepBadge.textContent =
            this.revealedCount !== null
              ? `Matrix ${cIdx + 1} / 10 (${this.revealedCount} plotted)`
              : `Matrix ${cIdx + 1} / 10`;
        } else {
          this.els.stepBadge.textContent = `Thresh ${tVal.toFixed(2)}`;
        }
        this._syncChips();
      },
      onSelectPresetModel: (modelKey) => {
        this.selectHeartModel(modelKey);
      },
      onSelectAUCShape: (sh) => {
        this.selectedShapeLabel = this.selectedShapeLabel === sh.label ? null : sh.label;
        this.els.stepBadge.textContent = `Shape = ${sh.area.toFixed(3)}`;
        const cap = document.getElementById('evAucCap');
        if (cap) {
          cap.textContent = `Selected ${sh.type === 'rect' ? 'Rectangle' : 'Triangle'}: ${sh.label} (Total NB AUC = 0.850)`;
        }
      },
      onToggleAUCShapes: (val) => {
        this.rightViewMode = 'auc_compare';
        this.showAUCShapes = Boolean(val);
        this._syncChips();
      }
    });

    this.barsRenderer = new EvalMetricBarsRenderer(this.els.barsCanvas, {
      onSelectMetric: (metric) => {
        this.setSpotlightMetric(metric);
      }
    });

    const ro = new ResizeObserver(() => {
      if (this.isActive) this.resizeAll();
    });
    ro.observe(this.els.probCanvas.parentElement);
    ro.observe(this.els.curveCanvas.parentElement);
    ro.observe(this.els.barsCanvas.parentElement);
  }

  resizeAll() {
    this.threshRenderer.resize();
    this.rocRenderer.resize();
    this.barsRenderer.resize();
  }

  setActive(active) {
    this.isActive = active;
    if (!active) {
      this.stopAutoSweep();
    } else {
      this.matrixView.invalidate();
      this.resizeAll();
      requestAnimationFrame(() => this.resizeAll());
    }
  }

  _buildPills() {
    this.els.chapterPills.innerHTML = '';
    EVAL_CHAPTERS.forEach((ch, idx) => {
      const b = document.createElement('button');
      b.className = 'chapter-pill';
      b.textContent = ch.shortTitle;
      b.addEventListener('click', () => this.goToChapter(idx));
      this.els.chapterPills.appendChild(b);
    });
  }

  _syncNearestCanonicalIdx(val) {
    let bestIdx = 0;
    let bestDiff = Infinity;
    CANONICAL_THRESHOLDS.forEach((ct, idx) => {
      const d = Math.abs(ct - val);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = idx;
      }
    });
    this.thresholdStepIdx = bestIdx;
  }

  getStrictZeroFPThreshold() {
    return this.datasetMode === 'imbalanced' ? 0.90 : 0.95;
  }

  getCatchAllThreshold() {
    return this.datasetMode === 'imbalanced' ? 0.80 : 0.195;
  }

  _bindEvents() {
    this.els.btnPrev.addEventListener('click', () => {
      if (this.chapterIdx > 0) this.goToChapter(this.chapterIdx - 1);
    });
    this.els.btnNext.addEventListener('click', () => {
      if (this.chapterIdx < EVAL_CHAPTERS.length - 1) this.goToChapter(this.chapterIdx + 1);
    });

    this.els.scenarioSelect.addEventListener('change', (e) => {
      const val = e.target.value;
      this.stopAutoSweep();
      if (val === 'heart_nb') {
        this.topCanvasMode = 'cv_split';
        this.matrixSource = 'preset';
        this.matrixMode = '2x2';
        const pair = this._getHeartPresetsForCurrentChapter();
        this.presetCounts = { ...(this.activeCVModel === 'lr' ? pair.lr : pair.nb) };
        this.els.stepBadge.textContent = this.activeCVModel === 'lr' ? 'Logistic Reg.' : 'Naive Bayes';
      } else if (val === 'troll2_balanced') {
        this.topCanvasMode = 'logistic_threshold';
        this.datasetMode = 'balanced';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.revealedCount = null;
        if (this.rightViewMode === 'pr') this.rightViewMode = 'roc';
        this.els.stepBadge.textContent = `Thresh ${this.targetThreshold.toFixed(2)}`;
      } else if (val === 'troll2_imbalanced') {
        this.topCanvasMode = 'logistic_threshold';
        this.datasetMode = 'imbalanced';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.revealedCount = null;
        this.rightViewMode = 'pr';
        this.els.stepBadge.textContent = `Thresh ${this.targetThreshold.toFixed(2)}`;
      }
      this._syncChips();
    });

    // Top-Left View Toggles (Keep Top Diagram & Matrix Dataset Cohesive!)
    this.els.btnViewSplit.addEventListener('click', () => {
      this.stopAutoSweep();
      this.topCanvasMode = 'cv_split';
      this.matrixSource = 'preset';
      this.matrixMode = '2x2';
      if (this.presetCounts.isTrollCustom) {
        const pair = this._getHeartPresetsForCurrentChapter();
        this.presetCounts = { ...(this.activeCVModel === 'lr' ? pair.lr : pair.nb) };
      }
      this.els.stepBadge.textContent = this.activeCVModel === 'lr' ? 'Logistic Reg.' : 'Naive Bayes';
      this._syncChips();
    });

    this.els.btnViewThresh.addEventListener('click', () => {
      this.stopAutoSweep();
      this.topCanvasMode = 'logistic_threshold';
      this.matrixSource = 'live_threshold';
      this.matrixMode = '2x2';
      this.els.stepBadge.textContent = `Thresh ${this.targetThreshold.toFixed(2)}`;
      this._syncChips();
    });

    // Confusion Matrix Topbar Toggles
    this.els.btnEditCells.addEventListener('click', () => {
      this.matrixMode = '2x2';
      this.editableCells = !this.editableCells;
      this._syncChips();
    });

    this.els.btnFlipAxes.addEventListener('click', () => {
      if (this.matrixMode !== '2x2') {
        this.matrixMode = '2x2';
        this.flippedOrientation = true;
      } else {
        this.flippedOrientation = !this.flippedOrientation;
      }
      this._syncChips();
    });

    this.els.btnCompare.addEventListener('click', () => {
      if (this.matrixMode === 'compare') {
        this.matrixMode = '2x2';
      } else {
        this.matrixMode = 'compare';
        this.comparePair = {
          left: MATRIX_PRESETS.heart_nb_metrics,
          right: MATRIX_PRESETS.heart_lr_metrics
        };
      }
      this._syncChips();
    });

    this.els.btnToggle3x3.addEventListener('click', () => {
      this.matrixMode = this.matrixMode === '3x3' ? '2x2' : '3x3';
      this._syncChips();
    });

    // Right Evaluation Curve Topbar Toggles
    this.els.curveViewROC.addEventListener('click', () => {
      this.rightViewMode = 'roc';
      this.showAUCShapes = false;
      this.revealedCount = null;
      this._syncChips();
    });

    this.els.curveViewAUC.addEventListener('click', () => {
      this.rightViewMode = 'auc_compare';
      this.showAUCShapes = false;
      this._syncChips();
    });

    this.els.curveViewShapes.addEventListener('click', () => {
      if (this.rightViewMode === 'auc_compare' && this.showAUCShapes) {
        this.showAUCShapes = false;
      } else {
        this.rightViewMode = 'auc_compare';
        this.showAUCShapes = true;
      }
      this._syncChips();
    });

    this.els.curveViewPR.addEventListener('click', () => {
      this.rightViewMode = 'pr';
      this.showAUCShapes = false;
      this._syncChips();
    });

    // Bottom Dock Step & Threshold Controls
    this.els.btnNextThresh.addEventListener('click', () => {
      this.stopAutoSweep();
      this.stepNextCanonicalThreshold();
    });
    this.els.btnAutoSweep.addEventListener('click', () => {
      if (this.isAutoSweeping) this.stopAutoSweep();
      else this.startAutoSweep();
    });
    this.els.btnThresh50.addEventListener('click', () => this.jumpToThreshold(0.50));
    this.els.btnThreshStrict.addEventListener('click', () => this.jumpToThreshold(this.getStrictZeroFPThreshold()));
    this.els.btnThreshCatchAll.addEventListener('click', () => this.jumpToThreshold(this.getCatchAllThreshold()));

    this.els.sliderThreshold.addEventListener('input', (e) => {
      this.stopAutoSweep();
      this.topCanvasMode = 'logistic_threshold';
      this.matrixSource = 'live_threshold';
      this.matrixMode = '2x2';
      this.targetThreshold = parseFloat(e.target.value);
      this.displayThreshold = this.targetThreshold;
      this.revealedCount = null;
      this._syncNearestCanonicalIdx(this.targetThreshold);
      this.els.stepBadge.textContent = `Thresh ${this.targetThreshold.toFixed(2)}`;
      this._syncChips();
    });

    // Metric Spotlight Buttons
    this.els.spotSens.addEventListener('click', () => this.setSpotlightMetric('sensitivity'));
    this.els.spotSpec.addEventListener('click', () => this.setSpotlightMetric('specificity'));
    this.els.spotPrec.addEventListener('click', () => this.setSpotlightMetric('precision'));
    this.els.spotFPR.addEventListener('click', () => this.setSpotlightMetric('fpr'));
  }

  setSpotlightMetric(metric) {
    this.spotlightTriggeredByCell = null;
    this.spotlightMetric = this.spotlightMetric === metric ? null : metric;
    this.matrixMode = '2x2';
    this._syncChips();
  }

  jumpToThreshold(val) {
    this.stopAutoSweep();
    this.topCanvasMode = 'logistic_threshold';
    this.matrixSource = 'live_threshold';
    this.matrixMode = '2x2';
    this.targetThreshold = val;
    if (this.rightViewMode === 'auc_compare') {
      this.rightViewMode = 'roc';
      this.showAUCShapes = false;
    }
    this.revealedCount = null;
    this._syncNearestCanonicalIdx(val);
    this.els.stepBadge.textContent = `Thresh ${val.toFixed(2)}`;
    this._syncChips();
  }

  stepNextCanonicalThreshold() {
    this.topCanvasMode = 'logistic_threshold';
    this.matrixSource = 'live_threshold';
    this.matrixMode = '2x2';
    if (this.rightViewMode === 'auc_compare') {
      this.rightViewMode = 'roc';
      this.showAUCShapes = false;
    }

    if (this.datasetMode === 'balanced') {
      if (this.revealedCount === null) {
        this.thresholdStepIdx = (this.thresholdStepIdx + 1) % CANONICAL_THRESHOLDS.length;
      } else if (this.revealedCount < CANONICAL_THRESHOLDS.length) {
        this.revealedCount += 1;
        this.thresholdStepIdx = this.revealedCount - 1;
      } else {
        this.revealedCount = 1;
        this.thresholdStepIdx = 0;
      }
      this.targetThreshold = CANONICAL_THRESHOLDS[this.thresholdStepIdx];
      this.els.stepBadge.textContent = `Matrix ${this.thresholdStepIdx + 1} / 10`;
    } else {
      let next = this.targetThreshold - 0.08;
      if (next < -0.01) next = 1.0;
      this.targetThreshold = Math.max(0, next);
      this.els.stepBadge.textContent = `Thresh ${this.targetThreshold.toFixed(2)}`;
    }

    this._syncChips();
  }

  startAutoSweep() {
    this.topCanvasMode = 'logistic_threshold';
    this.matrixSource = 'live_threshold';
    this.matrixMode = '2x2';
    if (this.rightViewMode === 'auc_compare') {
      this.rightViewMode = 'roc';
      this.showAUCShapes = false;
    }

    // If already sitting at the end of a sweep, restart from Threshold = 1.0!
    if (this.datasetMode === 'balanced') {
      const atEnd =
        (this.revealedCount !== null && this.revealedCount >= CANONICAL_THRESHOLDS.length) ||
        this.thresholdStepIdx >= CANONICAL_THRESHOLDS.length - 1;
      if (atEnd) {
        if (this.chapterIdx === 5 || this.revealedCount !== null) {
          this.revealedCount = 1;
        }
        this.thresholdStepIdx = 0;
        this.targetThreshold = CANONICAL_THRESHOLDS[0];
        this.displayThreshold = this.targetThreshold;
        this.els.stepBadge.textContent = 'Matrix 1 / 10';
      }
    } else if (this.targetThreshold <= 0.02) {
      this.targetThreshold = 1.0;
      this.displayThreshold = 1.0;
      this.els.stepBadge.textContent = 'Thresh 1.00';
    }

    this.isAutoSweeping = true;
    this.autoTimer = 0;
    this.els.btnAutoSweep.classList.add('playing');
    this.els.btnAutoSweep.textContent = '⏸ Pause';
    this._syncChips();
  }

  stopAutoSweep() {
    this.isAutoSweeping = false;
    this.els.btnAutoSweep.classList.remove('playing');
    this.els.btnAutoSweep.textContent = '▶ Sweep';
  }

  goToChapter(idx) {
    this.stopAutoSweep();
    this.chapterIdx = idx;
    this.visitedChapters.add(idx);
    const ch = EVAL_CHAPTERS[idx];
    const sc = ch.scene;

    this.els.chapterPills.querySelectorAll('.chapter-pill').forEach((p, i) => {
      p.classList.toggle('active', i === idx);
      p.classList.toggle('visited', this.visitedChapters.has(i));
    });

    this.els.btnPrev.disabled = idx === 0;
    this.els.btnNext.disabled = idx === EVAL_CHAPTERS.length - 1;
    this.els.storyKicker.textContent = ch.kicker;
    this.els.storyTitle.textContent = ch.title;
    this.els.storyBody.textContent = ch.body;

    this.topCanvasMode = sc.topCanvasMode;
    this.datasetMode = sc.datasetMode;
    this.matrixSource = sc.matrixSource;
    this.activeCVModel = 'nb';
    if (sc.presetKey && MATRIX_PRESETS[sc.presetKey]) {
      this.presetCounts = { ...MATRIX_PRESETS[sc.presetKey] };
    }
    this.matrixMode = sc.matrixMode;
    this.comparePair = {
      left: MATRIX_PRESETS.heart_nb_metrics,
      right: MATRIX_PRESETS.heart_lr_metrics
    };
    this.flippedOrientation = sc.flippedOrientation;
    this.spotlightMetric = sc.spotlightMetric;
    this.spotlightTriggeredByCell = null;
    this.editableCells = sc.editableCells;
    this.rightViewMode = sc.rightViewMode;
    this.revealedCount = sc.revealedCount;
    this.showAUCShapes = sc.showAUCShapes;
    this.selectedShapeLabel = null;
    this.showSweetSpots = sc.showSweetSpots;
    this.targetThreshold = sc.threshold;
    this.displayThreshold = sc.threshold;
    this._syncNearestCanonicalIdx(sc.threshold);

    this.els.stepBadge.textContent =
      sc.matrixSource === 'preset'
        ? 'Naive Bayes'
        : this.revealedCount !== null
        ? `Matrix ${this.revealedCount} / 10`
        : `Thresh ${sc.threshold.toFixed(2)}`;

    this._renderChapterCallout();
    this._syncChips();
  }

  _syncChips() {
    // Sync Header Scenario Select truthfully
    this.els.scenarioSelect.value =
      this.matrixSource === 'preset' && !this.presetCounts.isTrollCustom
        ? 'heart_nb'
        : this.datasetMode === 'imbalanced'
        ? 'troll2_imbalanced'
        : 'troll2_balanced';

    // Top-left toggles
    this.els.btnViewSplit.classList.toggle('on', this.topCanvasMode === 'cv_split');
    this.els.btnViewThresh.classList.toggle('on', this.topCanvasMode === 'logistic_threshold');

    // Confusion Matrix topbar toggles
    this.els.btnEditCells.classList.toggle('on', this.editableCells && this.matrixMode === '2x2');
    this.els.btnFlipAxes.classList.toggle('on', this.flippedOrientation && this.matrixMode === '2x2');
    this.els.btnCompare.classList.toggle('on', this.matrixMode === 'compare');
    this.els.btnToggle3x3.classList.toggle('on', this.matrixMode === '3x3');

    // Right Evaluation Curve topbar toggles
    this.els.curveViewROC.classList.toggle('on', this.rightViewMode === 'roc');
    this.els.curveViewAUC.classList.toggle('on', this.rightViewMode === 'auc_compare' && !this.showAUCShapes);
    this.els.curveViewShapes.classList.toggle('on', this.rightViewMode === 'auc_compare' && this.showAUCShapes);
    this.els.curveViewPR.classList.toggle('on', this.rightViewMode === 'pr');

    // Bottom Dock preset cutoff buttons
    const isLive = this.matrixSource === 'live_threshold';
    const strictT = this.getStrictZeroFPThreshold();
    const catchT = this.getCatchAllThreshold();
    this.els.btnThresh50.classList.toggle('on', isLive && Math.abs(this.targetThreshold - 0.50) < 0.008);
    this.els.btnThreshStrict.classList.toggle('on', isLive && Math.abs(this.targetThreshold - strictT) < 0.008);
    this.els.btnThreshCatchAll.classList.toggle('on', isLive && Math.abs(this.targetThreshold - catchT) < 0.008);

    // Bottom Dock spotlight buttons
    this.els.spotSens.classList.toggle('highlight', this.spotlightMetric === 'sensitivity');
    this.els.spotSpec.classList.toggle('highlight', this.spotlightMetric === 'specificity');
    this.els.spotPrec.classList.toggle('highlight', this.spotlightMetric === 'precision');
    this.els.spotFPR.classList.toggle('highlight', this.spotlightMetric === 'fpr');

    // Sync active Chapter Callout button highlights & live captions!
    this._syncCalloutHighlights();
  }

  _syncCalloutHighlights() {
    const ch = EVAL_CHAPTERS[this.chapterIdx];
    if (!ch) return;

    if (ch.calloutType === 'split_matrix') {
      const bNB = document.getElementById('evPickNB');
      const bLR = document.getElementById('evPickLR');
      const cap = document.getElementById('evSplitCap');
      const isNB = this.matrixSource === 'preset' && this.activeCVModel === 'nb';
      const isLR = this.matrixSource === 'preset' && this.activeCVModel === 'lr';
      bNB?.classList.toggle('highlight', isNB);
      bLR?.classList.toggle('highlight', isLR);
      if (cap) {
        cap.textContent = isLR
          ? 'Logistic Regression clears +5 more healthy patients (TN=115 vs 110), while catching 5 fewer Heart Disease cases!'
          : 'Naive Bayes catches +5 more Heart Disease patients (TP=142 vs 137), while clearing 5 fewer healthy people!';
      }
    } else if (ch.calloutType === 'matrix_rules') {
      document.getElementById('evActFlip')?.classList.toggle('highlight', this.matrixMode === '2x2' && this.flippedOrientation);
      document.getElementById('evAct3x3')?.classList.toggle('highlight', this.matrixMode === '3x3');
      document.getElementById('evActCompareTricky')?.classList.toggle('highlight', this.matrixMode === 'compare');
      const cap = document.getElementById('evRuleCap');
      if (cap) {
        if (this.matrixMode === '3x3') {
          cap.textContent = '3 Classes → 3×3 Matrix! Click any of the 9 movie cells on the left to inspect its exact meaning.';
        } else if (this.matrixMode === 'compare') {
          cap.textContent = 'All 4 counts differ! Click either mini-card on the left to load it into 2×2 view.';
        } else if (this.flippedOrientation) {
          cap.textContent = '⚠️ Axes Flipped (Rows=Predicted, Cols=Actual): Notice FN (22) and FP (29) swapped places!';
        } else {
          cap.textContent = 'Standard Orientation (Rows=Actual, Cols=Predicted): Click "Flip Rows ↔ Columns" to test the trap!';
        }
      }
    } else if (ch.calloutType === 'sens_spec') {
      document.getElementById('evSpotSensBtn')?.classList.toggle(
        'highlight',
        this.spotlightMetric === 'sensitivity' && this.activeCVModel === 'nb'
      );
      document.getElementById('evSpotSpecBtn')?.classList.toggle(
        'highlight',
        this.spotlightMetric === 'specificity' && this.activeCVModel === 'lr'
      );
    } else if (ch.calloutType === 'prec_recall_fpr') {
      document.getElementById('evSpotPrecBtn')?.classList.toggle('highlight', this.spotlightMetric === 'precision');
      document.getElementById('evSpotRecBtn')?.classList.toggle('highlight', this.spotlightMetric === 'sensitivity');
      document.getElementById('evSpotFprBtn')?.classList.toggle('highlight', this.spotlightMetric === 'fpr');
    } else if (ch.calloutType === 'thresholds') {
      const isLive = this.matrixSource === 'live_threshold';
      const t = this.targetThreshold;
      document.getElementById('evTh50')?.classList.toggle('highlight', isLive && Math.abs(t - 0.50) < 0.008);
      document.getElementById('evThEbola')?.classList.toggle('highlight', isLive && Math.abs(t - 0.01) < 0.006);
      document.getElementById('evThStrict')?.classList.toggle('highlight', isLive && Math.abs(t - 0.95) < 0.008);
      document.getElementById('evThZero')?.classList.toggle('highlight', isLive && t <= 0.002);
      document.getElementById('evThOne')?.classList.toggle('highlight', isLive && t >= 0.998);
    } else if (ch.calloutType === 'build_roc') {
      const allShown = this.revealedCount === null || this.revealedCount >= CANONICAL_THRESHOLDS.length;
      const atStart = this.revealedCount === 1 && Math.abs(this.targetThreshold - 1.0) < 0.005;
      document.getElementById('evCardRevealAll')?.classList.toggle('highlight', allShown);
      document.getElementById('evCardRestartROC')?.classList.toggle('highlight', atStart);
      const cap = document.getElementById('evBuildCap');
      if (cap) {
        const countShown = this.revealedCount === null ? 10 : this.revealedCount;
        cap.textContent = `Plotted ${countShown} of 10 thresholds · Click any dot on the ROC graph to inspect its Confusion Matrix!`;
      }
    } else if (ch.calloutType === 'auc_compare') {
      document.getElementById('evShowBothAUC')?.classList.toggle(
        'highlight',
        this.rightViewMode === 'auc_compare' && !this.showAUCShapes
      );
      document.getElementById('evShowRectTri')?.classList.toggle(
        'highlight',
        this.rightViewMode === 'auc_compare' && this.showAUCShapes
      );
      const cap = document.getElementById('evAucCap');
      if (cap && !this.selectedShapeLabel) {
        cap.textContent = this.showAUCShapes
          ? '3 Rectangles (0.500 + 0.200 + 0.100) + 2 Triangles (0.025 + 0.025) = Exact Naive Bayes AUC of 0.850!'
          : 'Logistic Regression covers 90% of the unit square (AUC = 0.90) vs. 85% for Naive Bayes (AUC = 0.85)!';
      }
    } else if (ch.calloutType === 'imbalanced_pr') {
      document.getElementById('evShowPRGraph')?.classList.toggle(
        'highlight',
        this.datasetMode === 'imbalanced' && this.rightViewMode === 'pr'
      );
      document.getElementById('evShowDeceptiveROC')?.classList.toggle(
        'highlight',
        this.datasetMode === 'imbalanced' && this.rightViewMode === 'roc'
      );
      document.getElementById('evLowerIntoCrowd')?.classList.toggle(
        'highlight',
        this.datasetMode === 'imbalanced' && this.matrixSource === 'live_threshold' && Math.abs(this.targetThreshold - 0.20) < 0.015
      );
    }
  }

  // =========================================================================
  // HANDS-ON "LEARN BY DOING" CHAPTER CALLOUT CARDS
  // =========================================================================
  _renderChapterCallout() {
    const ch = EVAL_CHAPTERS[this.chapterIdx];
    const box = this.els.callout;

    if (ch.calloutType === 'split_matrix') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evPickNB" class="btn-ghost-sm highlight">Test Naive Bayes (TP=142, TN=110)</button>
          <button type="button" id="evPickLR" class="btn-ghost-sm">Test Logistic Regression (TP=137, TN=115)</button>
        </div>
        <div id="evSplitCap" class="manim-caption">Naive Bayes catches +5 more Heart Disease patients (TP=142 vs 137), while clearing 5 fewer healthy people!</div>
      `;
      document.getElementById('evPickNB')?.addEventListener('click', () => this.selectHeartModel('nb'));
      document.getElementById('evPickLR')?.addEventListener('click', () => this.selectHeartModel('lr'));
    } else if (ch.calloutType === 'matrix_rules') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evActFlip" class="btn-ghost-sm">⚠️ Flip Rows ↔ Columns</button>
          <button type="button" id="evAct3x3" class="btn-ghost-sm">🎬 3×3 Movie Matrix</button>
          <button type="button" id="evActCompareTricky" class="btn-ghost-sm">⚖️ Tricky 2-Model Comparison</button>
        </div>
        <div id="evRuleCap" class="manim-caption">Standard Orientation (Rows=Actual, Cols=Predicted): Click "Flip Rows ↔ Columns" to test the trap!</div>
      `;
      document.getElementById('evActFlip')?.addEventListener('click', () => {
        if (this.matrixMode !== '2x2') {
          this.matrixMode = '2x2';
          this.flippedOrientation = true;
        } else {
          this.flippedOrientation = !this.flippedOrientation;
        }
        this._syncChips();
      });
      document.getElementById('evAct3x3')?.addEventListener('click', () => {
        this.matrixMode = this.matrixMode === '3x3' ? '2x2' : '3x3';
        this._syncChips();
      });
      document.getElementById('evActCompareTricky')?.addEventListener('click', () => {
        this.matrixMode = this.matrixMode === 'compare' ? '2x2' : 'compare';
        this.comparePair = {
          left: MATRIX_PRESETS.heart_nb_metrics,
          right: MATRIX_PRESETS.heart_lr_metrics
        };
        this._syncChips();
      });
    } else if (ch.calloutType === 'sens_spec') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evSpotSensBtn" class="btn-ghost-sm highlight">Spotlight Sensitivity (NB) = 142/171 = 83%</button>
          <button type="button" id="evSpotSpecBtn" class="btn-ghost-sm">Spotlight Specificity (LR) = 112/132 = 85%</button>
        </div>
        <div class="manim-caption">Click <strong>+</strong> or <strong>−</strong> inside any Confusion Matrix cell on the left to experiment live!</div>
      `;
      document.getElementById('evSpotSensBtn')?.addEventListener('click', () => {
        this.activeCVModel = 'nb';
        this.topCanvasMode = 'cv_split';
        this.matrixSource = 'preset';
        this.matrixMode = '2x2';
        this.presetCounts = { ...MATRIX_PRESETS.heart_nb_metrics };
        this.spotlightMetric = 'sensitivity';
        this.els.stepBadge.textContent = 'Naive Bayes';
        this._syncChips();
      });
      document.getElementById('evSpotSpecBtn')?.addEventListener('click', () => {
        this.activeCVModel = 'lr';
        this.topCanvasMode = 'cv_split';
        this.matrixSource = 'preset';
        this.matrixMode = '2x2';
        this.presetCounts = { ...MATRIX_PRESETS.heart_lr_metrics };
        this.spotlightMetric = 'specificity';
        this.els.stepBadge.textContent = 'Logistic Reg.';
        this._syncChips();
      });
    } else if (ch.calloutType === 'prec_recall_fpr') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evSpotPrecBtn" class="btn-ghost-sm highlight">Precision = 142/(142+22) = 87%</button>
          <button type="button" id="evSpotRecBtn" class="btn-ghost-sm">Recall = Sensitivity = TPR</button>
          <button type="button" id="evSpotFprBtn" class="btn-ghost-sm">FPR = 1 − Specificity</button>
        </div>
        <div class="manim-caption">Precision looks down the <strong>Predicted Yes column</strong>, whereas Recall/TPR looks across the <strong>Actual Yes row</strong>!</div>
      `;
      document.getElementById('evSpotPrecBtn')?.addEventListener('click', () => {
        this.matrixMode = '2x2';
        this.spotlightMetric = 'precision';
        this._syncChips();
      });
      document.getElementById('evSpotRecBtn')?.addEventListener('click', () => {
        this.matrixMode = '2x2';
        this.spotlightMetric = 'sensitivity';
        this._syncChips();
      });
      document.getElementById('evSpotFprBtn')?.addEventListener('click', () => {
        this.matrixMode = '2x2';
        this.spotlightMetric = 'fpr';
        this._syncChips();
      });
    } else if (ch.calloutType === 'thresholds') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evTh50" class="btn-ghost-sm highlight">Default (0.50)</button>
          <button type="button" id="evThEbola" class="btn-ghost-sm">🦠 Outbreak / Catch All (0.01 → 0 FN!)</button>
          <button type="button" id="evThStrict" class="btn-ghost-sm">🛡️ Zero False Positives (0.95 → 0 FP!)</button>
          <button type="button" id="evThZero" class="btn-ghost-sm">All Yes (0.0)</button>
          <button type="button" id="evThOne" class="btn-ghost-sm">All No (1.0)</button>
        </div>
        <div class="manim-caption">Grab and drag the dashed Cutoff Bar directly up &amp; down on the S-curve plot!</div>
      `;
      document.getElementById('evTh50')?.addEventListener('click', () => {
        this.datasetMode = 'balanced';
        this.jumpToThreshold(0.50);
      });
      document.getElementById('evThEbola')?.addEventListener('click', () => {
        this.datasetMode = 'balanced';
        this.jumpToThreshold(0.01);
      });
      document.getElementById('evThStrict')?.addEventListener('click', () => {
        this.datasetMode = 'balanced';
        this.jumpToThreshold(0.95);
      });
      document.getElementById('evThZero')?.addEventListener('click', () => {
        this.datasetMode = 'balanced';
        this.jumpToThreshold(0.0);
      });
      document.getElementById('evThOne')?.addEventListener('click', () => {
        this.datasetMode = 'balanced';
        this.jumpToThreshold(1.0);
      });
    } else if (ch.calloutType === 'build_roc') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evCardNextPt" class="btn-step-hero" style="flex:0 1 auto; padding:8px 14px;">⚡ Plot Next Threshold (+1)</button>
          <button type="button" id="evCardRevealAll" class="btn-ghost-sm">Reveal Full 10-Point ROC</button>
          <button type="button" id="evCardRestartROC" class="btn-ghost-sm highlight">Restart at (0, 0)</button>
        </div>
        <div id="evBuildCap" class="manim-caption">Plotted 1 of 10 thresholds · Click any dot on the ROC graph to inspect its Confusion Matrix!</div>
      `;
      document.getElementById('evCardNextPt')?.addEventListener('click', () => {
        this.stopAutoSweep();
        this.datasetMode = 'balanced';
        this.rightViewMode = 'roc';
        this.stepNextCanonicalThreshold();
      });
      document.getElementById('evCardRevealAll')?.addEventListener('click', () => {
        this.stopAutoSweep();
        this.datasetMode = 'balanced';
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.rightViewMode = 'roc';
        this.showAUCShapes = false;
        this.revealedCount = CANONICAL_THRESHOLDS.length;
        this.thresholdStepIdx = 6; // 0.195 sweet spot
        this.targetThreshold = CANONICAL_THRESHOLDS[6];
        this.els.stepBadge.textContent = 'Matrix 7 / 10 (All 10)';
        this._syncChips();
      });
      document.getElementById('evCardRestartROC')?.addEventListener('click', () => {
        this.stopAutoSweep();
        this.datasetMode = 'balanced';
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.rightViewMode = 'roc';
        this.showAUCShapes = false;
        this.revealedCount = 1;
        this.thresholdStepIdx = 0;
        this.targetThreshold = 1.0;
        this.els.stepBadge.textContent = 'Matrix 1 / 10';
        this._syncChips();
      });
    } else if (ch.calloutType === 'auc_compare') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evShowBothAUC" class="btn-ghost-sm highlight">Compare LR (0.90) vs. NB (0.85)</button>
          <button type="button" id="evShowRectTri" class="btn-ghost-sm">📐 Decompose Rectangles &amp; Triangles (0.850)</button>
        </div>
        <div id="evAucCap" class="manim-caption">Logistic Regression covers 90% of the unit square (AUC = 0.90) vs. 85% for Naive Bayes (AUC = 0.85)!</div>
      `;
      document.getElementById('evShowBothAUC')?.addEventListener('click', () => {
        this.rightViewMode = 'auc_compare';
        this.showAUCShapes = false;
        this.selectedShapeLabel = null;
        this._syncChips();
      });
      document.getElementById('evShowRectTri')?.addEventListener('click', () => {
        this.rightViewMode = 'auc_compare';
        this.showAUCShapes = !this.showAUCShapes;
        this.selectedShapeLabel = null;
        this._syncChips();
      });
    } else {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="evShowPRGraph" class="btn-ghost-sm highlight">Precision-Recall Graph (Exposes FP!)</button>
          <button type="button" id="evShowDeceptiveROC" class="btn-ghost-sm">⚠️ Compare Deceptive ROC (FPR ≈ 0.005!)</button>
          <button type="button" id="evLowerIntoCrowd" class="btn-ghost-sm">Test Cutoff = 0.20 (Watch Precision Drop!)</button>
        </div>
        <div class="manim-caption">With TN = 200, lowering cutoff to 0.20 keeps ROC looking tall — yet Precision plunges from 75% to 7%!</div>
      `;
      document.getElementById('evShowPRGraph')?.addEventListener('click', () => {
        this.stopAutoSweep();
        this.datasetMode = 'imbalanced';
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.rightViewMode = 'pr';
        this._syncChips();
      });
      document.getElementById('evShowDeceptiveROC')?.addEventListener('click', () => {
        this.stopAutoSweep();
        this.datasetMode = 'imbalanced';
        this.topCanvasMode = 'logistic_threshold';
        this.matrixSource = 'live_threshold';
        this.matrixMode = '2x2';
        this.rightViewMode = 'roc';
        this.revealedCount = null;
        this._syncChips();
      });
      document.getElementById('evLowerIntoCrowd')?.addEventListener('click', () => {
        this.datasetMode = 'imbalanced';
        this.jumpToThreshold(0.20);
      });
    }
  }

  // =========================================================================
  // 60FPS UPDATE & RENDER LOOP
  // =========================================================================
  tick(dt, timeSec) {
    if (!this.isActive) return;

    if (this.isAutoSweeping) {
      this.autoTimer += dt;
      if (this.autoTimer >= 0.52) {
        this.autoTimer = 0;
        this.stepNextCanonicalThreshold();
        const finishedBalanced =
          this.datasetMode === 'balanced' && this.thresholdStepIdx >= CANONICAL_THRESHOLDS.length - 1;
        const finishedImbalanced =
          this.datasetMode === 'imbalanced' && this.targetThreshold <= 0.005;
        if (finishedBalanced || finishedImbalanced) {
          this.stopAutoSweep();
        }
      }
    }

    const ease = 1 - Math.exp(-12 * dt);
    if (Math.abs(this.targetThreshold - this.displayThreshold) > 1e-4) {
      this.displayThreshold += (this.targetThreshold - this.displayThreshold) * ease;
      if (Math.abs(this.targetThreshold - this.displayThreshold) < 5e-4) {
        this.displayThreshold = this.targetThreshold;
      }
    }

    const samples = this.datasetMode === 'imbalanced' ? TROLL2_IMBALANCED_204 : TROLL2_BALANCED_9;
    const liveClass = classifyAtThreshold(samples, this.displayThreshold);
    const curves = computeCurvesAndAUC(
      samples,
      this.datasetMode === 'balanced' ? CANONICAL_THRESHOLDS : null
    );

    const isPreset = this.matrixSource === 'preset';
    const activeMetrics = isPreset ? computeMetricsFromCounts(this.presetCounts) : liveClass;

    // Matrix header title (separate from innerHTML so 60fps threshold tweening never destroys matrix DOM!)
    this.els.matrixTitle.textContent =
      this.matrixMode === '3x3'
        ? '3×3 Multi-Class Matrix (Favorite Movie)'
        : this.matrixMode === 'compare'
        ? 'Comparing Two Confusion Matrices'
        : !isPreset
        ? `Live Confusion Matrix (Cutoff = ${this.displayThreshold.toFixed(3).replace(/0+$/, '').replace(/\.$/, '.0')})`
        : this.presetCounts.name || 'Confusion Matrix';

    const useTrollLabels = !isPreset || Boolean(this.presetCounts.isTrollCustom);
    // Signature-guarded inside ConfusionMatrixView.render -> zero DOM thrashing!
    this.matrixView.render({
      matrixMode: this.matrixMode,
      counts: activeMetrics,
      comparePair: this.comparePair,
      flippedOrientation: this.flippedOrientation,
      spotlightMetric: this.spotlightMetric,
      editableCells: this.editableCells,
      positiveLabel: useTrollLabels ? 'Loves Troll 2 (Yes)' : 'Has Disease (Yes)',
      negativeLabel: useTrollLabels ? 'Hates Troll 2 (No)' : 'No Disease (No)'
    });

    // Update Top Summary, Slider & Fixed-Height Dock Inspector
    this.els.topSummary.innerHTML =
      `TPR/Recall = <span class="val-m">${(activeMetrics.tpr * 100).toFixed(0)}%</span>` +
      ` &nbsp;|&nbsp; Spec = <span class="val-b">${(activeMetrics.specificity * 100).toFixed(0)}%</span>` +
      ` &nbsp;|&nbsp; Prec = <span class="val-r2">${(activeMetrics.precision * 100).toFixed(0)}%</span>`;

    if (document.activeElement !== this.els.sliderThreshold) {
      this.els.sliderThreshold.value = this.displayThreshold.toFixed(3);
    }
    this.els.readoutThreshold.textContent = `T = ${this.displayThreshold.toFixed(3)}`;
    this.els.aucBadge.textContent =
      this.rightViewMode === 'auc_compare' && this.showAUCShapes
        ? 'NB AUC = 0.850'
        : isPreset && !this.presetCounts.isTrollCustom
        ? `Acc = ${(activeMetrics.accuracy * 100).toFixed(0)}%`
        : `AUC = ${curves.auc.toFixed(3)}`;

    this.els.inspectorLine.innerHTML = `
      <span>TP:<strong>${activeMetrics.tp}</strong> FN:<strong>${activeMetrics.fn}</strong> FP:<strong>${activeMetrics.fp}</strong> TN:<strong>${activeMetrics.tn}</strong></span>
      <span>TPR:<strong class="val-m">${activeMetrics.tpr.toFixed(2)}</strong> · FPR:<strong class="val-b">${activeMetrics.fpr.toFixed(3)}</strong> · Prec:<strong class="val-r2">${activeMetrics.precision.toFixed(2)}</strong></span>
    `;

    const heartPair = this._getHeartPresetsForCurrentChapter();

    // 1. Render Top-Left Threshold / Split Canvas
    this.threshRenderer.render({
      mode: this.topCanvasMode,
      activeModel: this.activeCVModel,
      nbSummary: heartPair.nb,
      lrSummary: heartPair.lr,
      threshold: this.displayThreshold,
      classifiedSamples: liveClass.classified,
      imbalanced: this.datasetMode === 'imbalanced',
      highlightFalseCalls: true,
      time: timeSec
    });

    // 2. Render Right ROC / AUC / Precision-Recall Canvas
    this.rocRenderer.render({
      viewMode: this.rightViewMode,
      curvePoints: curves.points,
      auc: curves.auc,
      revealedCount: this.revealedCount,
      currentMetrics: activeMetrics,
      showAUCShapes: this.showAUCShapes,
      selectedShapeLabel: this.selectedShapeLabel,
      showSweetSpots: this.showSweetSpots,
      isPresetMatrix: isPreset && !this.presetCounts.isTrollCustom,
      presetPair: {
        nb: computeMetricsFromCounts(heartPair.nb),
        lr: computeMetricsFromCounts(heartPair.lr)
      },
      activeCVModel: this.activeCVModel
    });

    // 3. Render Bottom-Right Clickable 4-Metric Bar Gauge
    this.barsRenderer.render(activeMetrics, dt, this.spotlightMetric);
  }
}
