// Main Interactive Controller for Tab 4: Preventing Overfitting with Regularization (Ridge, Lasso & Elastic Net)

import {
  FIVE_PERSON_SPLIT,
  FOUR_POINT_KINK_DATA,
  computeSquiggleMetrics,
  computeLineSSR,
  computeRegularizedScore,
  solveOptimalRegularizedLine,
  takeRegularizedGDStep,
  computeMultiFeatureParams,
  stepMultiFeatureGD,
  solveKinkOptimalSlope
} from './reg_math.js';
import { RegFitCanvasRenderer, RegBreakdownCanvasRenderer } from './reg_left_canvas.js';
import { RegObjectiveCanvasRenderer, RegShrinkageSparkRenderer } from './reg_right_canvas.js';
import { REG_CHAPTERS } from './reg_chapters.js';

export class RegularizationLabController {
  constructor() {
    this.isActive = false;
    this.chapterIdx = 0;
    this.visitedChapters = new Set([0]);

    this.leftMode = 'squiggle';       // 'squiggle' | 'line_split' | 'multi_swallow' | 'fan_4pt'
    this.rightMode = 'cv_lambda';     // 'objective_slope' | 'objective_dual' | 'cv_lambda'
    this.regType = 'ridge';           // 'ridge' | 'lasso' | 'elastic'
    this.elasticAlpha = 0.5;

    this.targetLambda = 0.0;
    this.displayLambda = 0.0;
    this.targetSlope = 1.30;
    this.displaySlope = 1.30;
    this.targetIntercept = 0.40;
    this.displayIntercept = 0.40;

    // Native GD state for 'multi_swallow' and 'squiggle' modes so Step GD works natively in ALL 4 views!
    this.customMultiSlopes = null;    // [slope_w, slope_s, slope_a] or null when locked to analytical
    this.squiggleWiggleScale = null;  // 0..1 or null when locked to analytical

    this.lockOptimal = true;
    this.showTestPoints = true;
    this.showResiduals = true;
    this.showLambdaFamily = false;
    this.showLambda400 = false;
    this.revealedSlopeDots = null;

    this.gdStepCount = 0;
    this.isAutoStepping = false;
    this.autoTimer = 0;

    this._cacheDOM();
    this._initRenderers();
    this._buildPills();
    this._bindEvents();
    this.goToChapter(0);
  }

  _cacheDOM() {
    this.els = {
      chapterPills: document.getElementById('regChapterPills'),
      penaltySelect: document.getElementById('regPenaltySelect'),

      topSummary: document.getElementById('regTopSummary'),
      modeSquiggle: document.getElementById('regModeSquiggle'),
      modeSplit: document.getElementById('regModeSplit'),
      modeSwallow: document.getElementById('regModeSwallow'),
      modeFan4: document.getElementById('regModeFan4'),
      toggleTestPts: document.getElementById('regToggleTestPts'),
      fitCanvas: document.getElementById('regFitCanvas'),

      breakdownTitle: document.getElementById('regBreakdownTitle'),
      btnRidge: document.getElementById('regBtnRidge'),
      btnLasso: document.getElementById('regBtnLasso'),
      btnElastic: document.getElementById('regBtnElastic'),
      breakdownCanvas: document.getElementById('regBreakdownCanvas'),

      storyKicker: document.getElementById('regStoryKicker'),
      btnPrev: document.getElementById('regBtnPrevChapter'),
      btnNext: document.getElementById('regBtnNextChapter'),
      storyTitle: document.getElementById('regStoryTitle'),
      storyBody: document.getElementById('regStoryBody'),
      callout: document.getElementById('regManimCallout'),

      viewObjSlope: document.getElementById('regViewObjSlope'),
      viewObjDual: document.getElementById('regViewObjDual'),
      viewCVLambda: document.getElementById('regViewCVLambda'),
      toggleLam400: document.getElementById('regToggleLam400'),
      curveCanvas: document.getElementById('regCurveCanvas'),

      stepBadge: document.getElementById('regStepBadge'),
      btnStepGD: document.getElementById('regBtnStepGD'),
      btnAutoGD: document.getElementById('regBtnAutoGD'),
      btnSnapOLS: document.getElementById('regBtnSnapOLS'),
      btnSnapOpt: document.getElementById('regBtnSnapOpt'),
      inspectorLine: document.getElementById('regInspectorLine'),

      lam0: document.getElementById('regLam0'),
      lam1: document.getElementById('regLam1'),
      lam10: document.getElementById('regLam10'),
      lam40: document.getElementById('regLam40'),
      sliderLambda: document.getElementById('regSliderLambda'),
      readoutLambda: document.getElementById('regReadoutLambda'),
      sliderSlope: document.getElementById('regSliderSlope'),
      readoutSlope: document.getElementById('regReadoutSlope'),

      zeroBadge: document.getElementById('regZeroBadge'),
      shrinkCanvas: document.getElementById('regShrinkSparkCanvas')
    };
  }

  _initRenderers() {
    this.fitRenderer = new RegFitCanvasRenderer(this.els.fitCanvas, {
      onScrubLambda: (lam) => {
        this.stopAutoStep();
        this.lockOptimal = true;
        this.customMultiSlopes = null;
        this.squiggleWiggleScale = null;
        this.setLambda(lam, true);
      },
      onClickSwallowCard: (key) => {
        this.stopAutoStep();
        if (key === 'a') {
          // Clicking Swallow card toggles Ridge (!=0) <-> Lasso (=0 Eliminated!) so user feels the difference!
          this.setRegType(this.regType === 'ridge' ? 'lasso' : 'ridge');
          if (this.targetLambda < 1) this.setLambda(2.0);
        } else if (key === 'intercept') {
          this.els.stepBadge.textContent = 'Intercept: 0 Penalty!';
        } else {
          this.els.stepBadge.textContent = key === 'w' ? 'Useful: Weight' : 'Useful: Shoe Size';
        }
      },
      onDragCandidateLine: (b, m) => {
        this.stopAutoStep();
        this.lockOptimal = false;
        this.targetIntercept = b;
        this.displayIntercept = b;
        this.targetSlope = m;
        this.displaySlope = m;
        this.els.stepBadge.textContent = `Manual m=${m.toFixed(2)}`;
        this._syncChips();
      }
    });

    this.breakdownRenderer = new RegBreakdownCanvasRenderer(this.els.breakdownCanvas, {
      onAction: (act) => {
        this.stopAutoStep();
        if (act === 'squiggle_overfit') {
          this.squiggleWiggleScale = null;
          this.setLambda(0, true);
        } else if (act === 'squiggle_sweet') {
          this.squiggleWiggleScale = null;
          this.setLambda(2.5, true);
        } else if (act === 'set_ridge') {
          this.setRegType('ridge');
        } else if (act === 'set_lasso') {
          this.setRegType('lasso');
        } else if (act === 'set_elastic') {
          this.setRegType('elastic');
        } else if (act === 'snap_ols') {
          this.snapToOLS();
        } else if (act === 'snap_optimal') {
          this.snapToOptimal();
        }
      }
    });

    this.objRenderer = new RegObjectiveCanvasRenderer(this.els.curveCanvas, {
      onScrubLambda: (lam) => {
        this.stopAutoStep();
        this.lockOptimal = true;
        this.customMultiSlopes = null;
        this.squiggleWiggleScale = null;
        this.setLambda(lam, true);
      },
      onScrubSlope: (mVal) => {
        this.stopAutoStep();
        if (this.leftMode === 'squiggle' || this.leftMode === 'multi_swallow') {
          this.leftMode = 'fan_4pt';
          this._syncSliderBounds();
        }
        this.lockOptimal = false;
        this.targetSlope = mVal;
        this.displaySlope = mVal;
        if (this.leftMode === 'line_split') {
          this.targetIntercept = 1.80 - mVal * 1.076923;
          this.displayIntercept = this.targetIntercept;
        } else {
          this.targetIntercept = FOUR_POINT_KINK_DATA.b0;
          this.displayIntercept = this.targetIntercept;
        }
        this.els.stepBadge.textContent = `Slope m=${mVal.toFixed(2)}`;
        this._syncChips();
      }
    });

    this.shrinkRenderer = new RegShrinkageSparkRenderer(this.els.shrinkCanvas, {
      onScrubLambda: (lam) => {
        this.stopAutoStep();
        this.lockOptimal = true;
        this.customMultiSlopes = null;
        this.squiggleWiggleScale = null;
        this.setLambda(lam, true);
      }
    });

    const ro = new ResizeObserver(() => {
      if (this.isActive) this.resizeAll();
    });
    ro.observe(this.els.fitCanvas.parentElement);
    ro.observe(this.els.breakdownCanvas.parentElement);
    ro.observe(this.els.curveCanvas.parentElement);
    ro.observe(this.els.shrinkCanvas.parentElement);
  }

  resizeAll() {
    this.fitRenderer.resize();
    this.breakdownRenderer.resize();
    this.objRenderer.resize();
    this.shrinkRenderer.resize();
  }

  setActive(active) {
    this.isActive = active;
    if (!active) {
      this.stopAutoStep();
    } else {
      this.resizeAll();
      requestAnimationFrame(() => this.resizeAll());
    }
  }

  _buildPills() {
    this.els.chapterPills.innerHTML = '';
    REG_CHAPTERS.forEach((ch, idx) => {
      const b = document.createElement('button');
      b.className = 'chapter-pill';
      b.textContent = ch.shortTitle;
      b.addEventListener('click', () => this.goToChapter(idx));
      this.els.chapterPills.appendChild(b);
    });
  }

  _getMaxSliderLambda() {
    if (this.showLambda400) return 400;
    if (this.leftMode === 'fan_4pt') return 60;
    if (this.leftMode === 'multi_swallow') return 24;
    if (this.leftMode === 'squiggle') return 8;
    return 10;
  }

  _syncSliderBounds() {
    const maxL = this._getMaxSliderLambda();
    this.els.sliderLambda.max = String(maxL);
    this.els.sliderLambda.step = maxL >= 60 ? '0.5' : '0.1';

    if (this.leftMode === 'fan_4pt') {
      this.els.sliderSlope.min = '-0.30';
      this.els.sliderSlope.max = '0.90';
    } else {
      this.els.sliderSlope.min = '-0.20';
      this.els.sliderSlope.max = '1.60';
    }
  }

  _computeCurrentOptimalLine(lam = this.targetLambda) {
    if (this.leftMode === 'fan_4pt') {
      return {
        b: FOUR_POINT_KINK_DATA.b0,
        m: solveKinkOptimalSlope(lam, this.regType, this.elasticAlpha)
      };
    }
    const opt = solveOptimalRegularizedLine(FIVE_PERSON_SPLIT.train, lam, this.regType, this.elasticAlpha);
    return { b: opt.b, m: opt.m };
  }

  setLambda(lam, immediate = false) {
    const maxL = Math.max(this._getMaxSliderLambda(), lam);
    if (maxL > parseFloat(this.els.sliderLambda.max)) {
      this.els.sliderLambda.max = String(maxL);
    }
    this.targetLambda = Math.max(0, lam);
    if (immediate) this.displayLambda = this.targetLambda;

    this.customMultiSlopes = null;
    this.squiggleWiggleScale = null;

    if (this.lockOptimal) {
      const opt = this._computeCurrentOptimalLine(this.targetLambda);
      this.targetIntercept = opt.b;
      this.targetSlope = opt.m;
      if (immediate) {
        this.displayIntercept = opt.b;
        this.displaySlope = opt.m;
      }
    }
    this.els.stepBadge.textContent = `λ = ${this.targetLambda.toFixed(1)}`;
    this._syncChips();
  }

  setRegType(rType) {
    this.regType = rType;
    this.customMultiSlopes = null;
    this.squiggleWiggleScale = null;
    if (this.lockOptimal) {
      const opt = this._computeCurrentOptimalLine(this.targetLambda);
      this.targetIntercept = opt.b;
      this.targetSlope = opt.m;
    }
    this._syncChips();
  }

  snapToOLS() {
    this.stopAutoStep();
    this.gdStepCount = 0;

    if (this.leftMode === 'squiggle') {
      this.squiggleWiggleScale = 1.0;
      this.setLambda(0);
      this.els.stepBadge.textContent = 'OLS Squiggle (λ=0)';
      return;
    }

    if (this.leftMode === 'multi_swallow') {
      this.lockOptimal = false;
      this.customMultiSlopes = [0.80, 0.65, 0.35]; // Unregularized OLS slopes!
      this.els.stepBadge.textContent = 'OLS Slopes (λ=0)';
      this._syncChips();
      return;
    }

    this.lockOptimal = false;
    if (this.leftMode === 'fan_4pt') {
      this.targetIntercept = FOUR_POINT_KINK_DATA.b0;
      this.targetSlope = solveKinkOptimalSlope(0, 'ridge');
    } else {
      this.targetIntercept = 0.40;
      this.targetSlope = 1.30;
    }
    this.els.stepBadge.textContent = `OLS m=${this.targetSlope.toFixed(2)}`;
    this._syncChips();
  }

  snapToOptimal() {
    this.stopAutoStep();
    this.lockOptimal = true;
    this.gdStepCount = 0;
    this.customMultiSlopes = null;
    this.squiggleWiggleScale = null;

    if (this.leftMode === 'squiggle') {
      if (this.targetLambda < 0.2) this.setLambda(2.5);
      this.els.stepBadge.textContent = `Optimal λ=${this.targetLambda.toFixed(1)}`;
      this._syncChips();
      return;
    }

    if (this.leftMode === 'multi_swallow') {
      if (this.targetLambda < 0.2) this.setLambda(2.0);
      const m = computeMultiFeatureParams(this.targetLambda, this.regType, this.elasticAlpha);
      this.els.stepBadge.textContent = `Swallow=${m.features[2].slope.toFixed(3)}`;
      this._syncChips();
      return;
    }

    const opt = this._computeCurrentOptimalLine(this.targetLambda);
    this.targetIntercept = opt.b;
    this.targetSlope = opt.m;
    this.els.stepBadge.textContent = `Optimal m*=${opt.m.toFixed(3)}`;
    this._syncChips();
  }

  takeGDStep(steps = 1) {
    // Native GD inside ALL 4 modes — NEVER hijacks or destroys the user's current plot!
    if (this.leftMode === 'squiggle') {
      if (this.targetLambda < 0.2) {
        this.targetLambda = 2.5;
        this.displayLambda = 2.5;
      }
      if (this.squiggleWiggleScale === null) this.squiggleWiggleScale = 1.0;
      const targetScale = 1 / (1 + 1.4 * this.targetLambda);
      for (let i = 0; i < steps; i++) {
        this.squiggleWiggleScale += (targetScale - this.squiggleWiggleScale) * 0.28;
        this.gdStepCount += 1;
      }
      this.lockOptimal = false;
      this.els.stepBadge.textContent = `GD Step ${this.gdStepCount}`;
      this._syncChips();
      return;
    }

    if (this.leftMode === 'multi_swallow') {
      if (this.targetLambda < 0.2) {
        this.targetLambda = 2.0;
        this.displayLambda = 2.0;
      }
      if (!this.customMultiSlopes) {
        this.customMultiSlopes = [0.80, 0.65, 0.35];
      }
      for (let i = 0; i < steps; i++) {
        this.customMultiSlopes = stepMultiFeatureGD(
          this.customMultiSlopes,
          this.targetLambda,
          this.regType,
          this.elasticAlpha
        );
        this.gdStepCount += 1;
      }
      this.lockOptimal = false;
      this.els.stepBadge.textContent = `GD Step ${this.gdStepCount}`;
      this._syncChips();
      return;
    }

    this.lockOptimal = false;
    for (let i = 0; i < steps; i++) {
      if (this.leftMode === 'fan_4pt') {
        const lr = 0.35 / (36 + this.targetLambda);
        let dSSR_dm = 0;
        const b0 = FOUR_POINT_KINK_DATA.b0;
        for (const p of FOUR_POINT_KINK_DATA.points) {
          dSSR_dm += -2 * p.x * (p.y - (b0 + this.targetSlope * p.x));
        }
        if (this.regType === 'ridge') {
          this.targetSlope -= lr * (dSSR_dm + 2 * this.targetLambda * this.targetSlope);
        } else {
          const l2 = this.regType === 'elastic' ? 2 * this.targetLambda * (1 - this.elasticAlpha) * this.targetSlope : 0;
          const unpen = this.targetSlope - lr * (dSSR_dm + l2);
          const shrink = lr * this.targetLambda * (this.regType === 'elastic' ? this.elasticAlpha : 1);
          this.targetSlope = unpen > shrink ? unpen - shrink : unpen < -shrink ? unpen + shrink : 0;
        }
      } else {
        const lr = 0.13 / (1 + 0.18 * this.targetLambda);
        const res = takeRegularizedGDStep(
          FIVE_PERSON_SPLIT.train,
          this.targetIntercept,
          this.targetSlope,
          this.targetLambda,
          lr,
          this.regType,
          this.elasticAlpha
        );
        this.targetIntercept = res.nextB;
        this.targetSlope = res.nextM;
      }
      this.gdStepCount += 1;
    }

    this.els.stepBadge.textContent = `GD Step ${this.gdStepCount}`;
    this._syncChips();
  }

  startAutoStep() {
    if (this.leftMode === 'squiggle') {
      if (this.targetLambda < 0.2) {
        this.targetLambda = 2.5;
        this.displayLambda = 2.5;
      }
      this.squiggleWiggleScale = 1.0;
      this.gdStepCount = 0;
    } else if (this.leftMode === 'multi_swallow') {
      if (this.targetLambda < 0.2) {
        this.targetLambda = 2.0;
        this.displayLambda = 2.0;
      }
      const targetM = computeMultiFeatureParams(this.targetLambda, this.regType, this.elasticAlpha).features.map((f) => f.slope);
      const atOpt =
        !this.customMultiSlopes ||
        this.customMultiSlopes.every((v, i) => Math.abs(v - targetM[i]) < 0.005);
      if (atOpt) {
        this.customMultiSlopes = [0.80, 0.65, 0.35];
        this.gdStepCount = 0;
      }
    } else {
      const opt = this._computeCurrentOptimalLine(this.targetLambda);
      if (Math.abs(this.targetSlope - opt.m) < 0.01) {
        this.snapToOLS();
      }
    }

    this.isAutoStepping = true;
    this.autoTimer = 0;
    this.els.btnAutoGD.classList.add('playing');
    this.els.btnAutoGD.textContent = '⏸ Pause';
  }

  stopAutoStep() {
    this.isAutoStepping = false;
    this.els.btnAutoGD.classList.remove('playing');
    this.els.btnAutoGD.textContent = '▶ Auto GD';
  }

  _bindEvents() {
    this.els.btnPrev.addEventListener('click', () => {
      if (this.chapterIdx > 0) this.goToChapter(this.chapterIdx - 1);
    });
    this.els.btnNext.addEventListener('click', () => {
      if (this.chapterIdx < REG_CHAPTERS.length - 1) this.goToChapter(this.chapterIdx + 1);
    });

    this.els.penaltySelect.addEventListener('change', (e) => {
      this.setRegType(e.target.value);
    });

    const switchLeftMode = (m) => {
      this.stopAutoStep();
      this.leftMode = m;
      this.customMultiSlopes = null;
      this.squiggleWiggleScale = null;
      if (m === 'fan_4pt') {
        if (this.rightMode === 'cv_lambda') this.rightMode = 'objective_slope';
        this.showLambdaFamily = true;
        if (this.targetLambda < 0.5) this.targetLambda = 10;
      } else if (m === 'squiggle' || m === 'multi_swallow') {
        this.rightMode = 'cv_lambda';
        this.showLambda400 = false;
        if (this.targetLambda > 24) this.targetLambda = 2.5;
      } else if (m === 'line_split') {
        this.showLambda400 = false;
        if (this.targetLambda > 10) this.targetLambda = 1.0;
        if (this.rightMode === 'objective_dual') this.rightMode = 'objective_slope';
      }
      this._syncSliderBounds();
      this.displayLambda = this.targetLambda;
      this.snapToOptimal();
    };
    this.els.modeSquiggle.addEventListener('click', () => switchLeftMode('squiggle'));
    this.els.modeSplit.addEventListener('click', () => switchLeftMode('line_split'));
    this.els.modeSwallow.addEventListener('click', () => switchLeftMode('multi_swallow'));
    this.els.modeFan4.addEventListener('click', () => switchLeftMode('fan_4pt'));

    this.els.toggleTestPts.addEventListener('click', () => {
      this.showTestPoints = !this.showTestPoints;
      this._syncChips();
    });

    this.els.btnRidge.addEventListener('click', () => this.setRegType('ridge'));
    this.els.btnLasso.addEventListener('click', () => this.setRegType('lasso'));
    this.els.btnElastic.addEventListener('click', () => this.setRegType('elastic'));

    // Right curve view mode chips (auto-align leftMode when user chooses a 1D slope curve!)
    this.els.viewObjSlope.addEventListener('click', () => {
      this.rightMode = 'objective_slope';
      if (this.leftMode === 'squiggle' || this.leftMode === 'multi_swallow') {
        this.leftMode = 'fan_4pt';
        this.showLambdaFamily = true;
        if (this.targetLambda < 0.5) this.targetLambda = 10;
        this._syncSliderBounds();
        this.snapToOptimal();
      }
      this._syncChips();
    });

    this.els.viewObjDual.addEventListener('click', () => {
      this.rightMode = 'objective_dual';
      if (this.leftMode !== 'fan_4pt') {
        this.leftMode = 'fan_4pt';
        this.showLambdaFamily = false;
        if (this.targetLambda < 5) this.targetLambda = 35;
        this._syncSliderBounds();
        this.snapToOptimal();
      }
      this._syncChips();
    });

    this.els.viewCVLambda.addEventListener('click', () => {
      this.rightMode = 'cv_lambda';
      this.showLambda400 = false;
      if (this.leftMode === 'fan_4pt') {
        this.leftMode = 'line_split';
        if (this.targetLambda > 8) this.targetLambda = 1.0;
        this._syncSliderBounds();
        this.snapToOptimal();
      }
      this._syncChips();
    });

    this.els.toggleLam400.addEventListener('click', () => {
      this.showLambda400 = !this.showLambda400;
      this.leftMode = 'fan_4pt';
      this.rightMode = 'objective_slope';
      this.showLambdaFamily = true;
      this._syncSliderBounds();
      if (this.showLambda400) {
        this.setRegType('ridge');
        this.lockOptimal = true;
        this.setLambda(400);
      } else if (this.targetLambda > 60) {
        this.setLambda(40);
      }
      this._syncChips();
    });

    this.els.btnStepGD.addEventListener('click', () => {
      this.stopAutoStep();
      this.takeGDStep(1);
    });
    this.els.btnAutoGD.addEventListener('click', () => {
      if (this.isAutoStepping) this.stopAutoStep();
      else this.startAutoStep();
    });
    this.els.btnSnapOLS.addEventListener('click', () => this.snapToOLS());
    this.els.btnSnapOpt.addEventListener('click', () => this.snapToOptimal());

    this.els.lam0.addEventListener('click', () => {
      this.lockOptimal = true;
      this.setLambda(0);
    });
    this.els.lam1.addEventListener('click', () => {
      this.lockOptimal = true;
      this.setLambda(1);
    });
    this.els.lam10.addEventListener('click', () => {
      this.lockOptimal = true;
      if (this.leftMode === 'squiggle') this.leftMode = 'line_split';
      this._syncSliderBounds();
      this.setLambda(10);
    });
    this.els.lam40.addEventListener('click', () => {
      this.lockOptimal = true;
      if (this.leftMode === 'line_split' || this.leftMode === 'squiggle') {
        this.leftMode = 'fan_4pt';
        if (this.rightMode === 'cv_lambda') this.rightMode = 'objective_slope';
        this.showLambdaFamily = true;
      }
      this._syncSliderBounds();
      this.setLambda(40);
    });

    this.els.sliderLambda.addEventListener('input', (e) => {
      this.stopAutoStep();
      this.lockOptimal = true;
      this.setLambda(parseFloat(e.target.value), true);
    });

    this.els.sliderSlope.addEventListener('input', (e) => {
      this.stopAutoStep();
      if (this.leftMode === 'squiggle' || this.leftMode === 'multi_swallow') {
        this.leftMode = 'line_split';
        this.rightMode = 'objective_slope';
        if (this.targetLambda > 10) this.targetLambda = 1.0;
        this._syncSliderBounds();
      }
      this.lockOptimal = false;
      const mVal = parseFloat(e.target.value);
      this.targetSlope = mVal;
      this.displaySlope = mVal;
      if (this.leftMode === 'line_split') {
        this.targetIntercept = 1.80 - mVal * 1.076923;
        this.displayIntercept = this.targetIntercept;
      } else {
        this.targetIntercept = FOUR_POINT_KINK_DATA.b0;
        this.displayIntercept = this.targetIntercept;
      }
      this.els.stepBadge.textContent = `Slope m=${mVal.toFixed(2)}`;
      this._syncChips();
    });
  }

  goToChapter(idx) {
    this.stopAutoStep();
    this.chapterIdx = idx;
    this.visitedChapters.add(idx);
    const ch = REG_CHAPTERS[idx];
    const sc = ch.scene;

    this.els.chapterPills.querySelectorAll('.chapter-pill').forEach((p, i) => {
      p.classList.toggle('active', i === idx);
      p.classList.toggle('visited', this.visitedChapters.has(i));
    });

    this.els.btnPrev.disabled = idx === 0;
    this.els.btnNext.disabled = idx === REG_CHAPTERS.length - 1;
    this.els.storyKicker.textContent = ch.kicker;
    this.els.storyTitle.textContent = ch.title;
    this.els.storyBody.textContent = ch.body;

    this.leftMode = sc.leftMode;
    this.rightMode = sc.rightMode;
    this.regType = sc.regType;
    this.lockOptimal = sc.lockOptimal;
    this.showLambdaFamily = sc.showLambdaFamily;
    this.showLambda400 = sc.showLambda400;
    this.revealedSlopeDots = sc.revealedSlopeDots;
    this.customMultiSlopes = null;
    this.squiggleWiggleScale = null;
    this.gdStepCount = 0;

    this._syncSliderBounds();
    this.targetLambda = sc.lambda;
    this.displayLambda = sc.lambda;

    if (sc.lockOptimal) {
      const opt = this._computeCurrentOptimalLine(sc.lambda);
      this.targetIntercept = opt.b;
      this.displayIntercept = opt.b;
      this.targetSlope = opt.m;
      this.displaySlope = opt.m;
    } else {
      this.targetIntercept = sc.candidateIntercept;
      this.displayIntercept = sc.candidateIntercept;
      this.targetSlope = sc.candidateSlope;
      this.displaySlope = sc.candidateSlope;
    }

    this.els.stepBadge.textContent = `λ = ${sc.lambda.toFixed(1)}`;
    this._renderChapterCallout();
    this._syncChips();
  }

  _syncChips() {
    this.els.penaltySelect.value = this.regType;

    this.els.modeSquiggle.classList.toggle('on', this.leftMode === 'squiggle');
    this.els.modeSplit.classList.toggle('on', this.leftMode === 'line_split');
    this.els.modeSwallow.classList.toggle('on', this.leftMode === 'multi_swallow');
    this.els.modeFan4.classList.toggle('on', this.leftMode === 'fan_4pt');

    // Only show Test Data toggle in modes that actually have Blue Test points!
    const hasTestPts = this.leftMode === 'squiggle' || this.leftMode === 'line_split';
    this.els.toggleTestPts.classList.toggle('hidden', !hasTestPts);
    this.els.toggleTestPts.classList.toggle('on', this.showTestPoints);

    this.els.btnRidge.classList.toggle('on', this.regType === 'ridge');
    this.els.btnLasso.classList.toggle('on', this.regType === 'lasso');
    this.els.btnElastic.classList.toggle('on', this.regType === 'elastic');

    this.els.viewObjSlope.classList.toggle('on', this.rightMode === 'objective_slope');
    this.els.viewObjDual.classList.toggle('on', this.rightMode === 'objective_dual');
    this.els.viewCVLambda.classList.toggle('on', this.rightMode === 'cv_lambda');
    this.els.toggleLam400.classList.toggle('on', this.showLambda400);

    this.els.lam0.classList.toggle('highlight', Math.abs(this.targetLambda - 0) < 0.05);
    this.els.lam1.classList.toggle('highlight', Math.abs(this.targetLambda - 1) < 0.08);
    this.els.lam10.classList.toggle('highlight', Math.abs(this.targetLambda - 10) < 0.25);
    this.els.lam40.classList.toggle('highlight', Math.abs(this.targetLambda - 40) < 0.5);

    const olsM = this.leftMode === 'fan_4pt' ? solveKinkOptimalSlope(0, 'ridge') : 1.3;
    const isAtOLS =
      (this.leftMode === 'squiggle' && this.targetLambda < 0.05) ||
      (this.leftMode === 'multi_swallow' && Boolean(this.customMultiSlopes) && Math.abs(this.customMultiSlopes[2] - 0.35) < 0.01) ||
      ((this.leftMode === 'line_split' || this.leftMode === 'fan_4pt') &&
        (!this.lockOptimal && Math.abs(this.targetSlope - olsM) < 0.02));

    this.els.btnSnapOLS.classList.toggle('highlight', isAtOLS);
    this.els.btnSnapOpt.classList.toggle('highlight', this.lockOptimal && !isAtOLS);

    this._syncCalloutHighlights();
  }

  _syncCalloutHighlights() {
    const ch = REG_CHAPTERS[this.chapterIdx];
    if (!ch) return;

    if (ch.calloutType === 'overfit_squiggle') {
      document.getElementById('rgSqZero')?.classList.toggle('highlight', this.targetLambda < 0.15 && this.squiggleWiggleScale === null);
      document.getElementById('rgSqSweet')?.classList.toggle(
        'highlight',
        Math.abs(this.targetLambda - 2.5) < 0.35 && this.squiggleWiggleScale === null
      );
      document.getElementById('rgSqHigh')?.classList.toggle('highlight', this.targetLambda >= 6.0);
    } else if (ch.calloutType === 'ridge_intro') {
      const bBlack = document.getElementById('rgLineBlack');
      const bGreen = document.getElementById('rgLineGreen');
      const atOLS = Math.abs(this.targetSlope - 1.3) < 0.05;
      const atGreen = Math.abs(this.targetSlope - 0.6) < 0.05;
      bBlack?.classList.toggle('highlight', atOLS);
      bGreen?.classList.toggle('highlight', atGreen);
      if (bBlack && bGreen) {
        if (this.regType === 'lasso') {
          bBlack.textContent = 'Steep Black Line: 0 + 1×|1.3| = 1.30';
          bGreen.textContent = '★ Lasso Green Line: 0.4 + 1×|0.6| = 1.00';
        } else if (this.regType === 'elastic') {
          bBlack.textContent = 'Steep Black Line (Score = 1.50)';
          bGreen.textContent = '★ Elastic Green Line (Score = 0.88)';
        } else {
          bBlack.textContent = 'Steep Black Line: 0 + 1×1.3² = 1.69';
          bGreen.textContent = '★ Ridge Green Line: 0.4 + 1×0.6² = 0.76';
        }
      }
    } else if (ch.calloutType === 'lambda_cv_gd') {
      document.getElementById('rgLam0')?.classList.toggle('highlight', Math.abs(this.targetLambda - 0) < 0.05);
      document.getElementById('rgLam1')?.classList.toggle('highlight', Math.abs(this.targetLambda - 1) < 0.08);
      document.getElementById('rgLam2')?.classList.toggle('highlight', Math.abs(this.targetLambda - 2) < 0.08);
      document.getElementById('rgLam3')?.classList.toggle('highlight', Math.abs(this.targetLambda - 3) < 0.08);
      document.getElementById('rgLamInf')?.classList.toggle('highlight', this.targetLambda >= 25);
    } else if (ch.calloutType === 'multi_swallow' || ch.calloutType === 'lasso_vs_ridge') {
      document.getElementById('rgSwRidge')?.classList.toggle(
        'highlight',
        this.leftMode === 'multi_swallow' && this.regType === 'ridge'
      );
      document.getElementById('rgSwLasso')?.classList.toggle(
        'highlight',
        this.leftMode === 'multi_swallow' && this.regType === 'lasso'
      );
      document.getElementById('rgSwElastic')?.classList.toggle(
        'highlight',
        this.leftMode === 'multi_swallow' && this.regType === 'elastic'
      );
      document.getElementById('rgLasso10vs13')?.classList.toggle(
        'highlight',
        this.leftMode === 'line_split' && this.regType === 'lasso'
      );
    } else if (ch.calloutType === 'ridge_parabolas') {
      const bDots = document.getElementById('rgBuildDots');
      if (bDots) {
        bDots.classList.toggle('highlight', this.revealedSlopeDots !== null);
        bDots.textContent =
          this.revealedSlopeDots !== null
            ? `Step Slope Dots (${this.revealedSlopeDots}/5)`
            : 'Step Slope Dots (0→0.8)';
      }
      document.getElementById('rgP0')?.classList.toggle(
        'highlight',
        this.revealedSlopeDots === null && Math.abs(this.targetLambda - 0) < 0.2 && !this.showLambda400
      );
      document.getElementById('rgP10')?.classList.toggle('highlight', Math.abs(this.targetLambda - 10) < 0.3);
      document.getElementById('rgP20')?.classList.toggle('highlight', Math.abs(this.targetLambda - 20) < 0.3);
      document.getElementById('rgP40')?.classList.toggle('highlight', Math.abs(this.targetLambda - 40) < 0.5);
      document.getElementById('rgP400')?.classList.toggle('highlight', this.showLambda400);
    } else if (ch.calloutType === 'lasso_kink') {
      document.getElementById('rgK0')?.classList.toggle('highlight', Math.abs(this.targetLambda - 0) < 0.2);
      document.getElementById('rgK10')?.classList.toggle('highlight', Math.abs(this.targetLambda - 10) < 0.3);
      document.getElementById('rgK20')?.classList.toggle('highlight', Math.abs(this.targetLambda - 20) < 0.3);
      document.getElementById('rgK40')?.classList.toggle('highlight', Math.abs(this.targetLambda - 40) < 0.5);
    } else if (ch.calloutType === 'sandbox_dual') {
      document.getElementById('rgSbBelow')?.classList.toggle('highlight', Math.abs(this.targetLambda - 15) < 1);
      document.getElementById('rgSbZero')?.classList.toggle('highlight', this.targetLambda >= 31.7);
    }
  }

  _renderChapterCallout() {
    const ch = REG_CHAPTERS[this.chapterIdx];
    const box = this.els.callout;

    if (ch.calloutType === 'overfit_squiggle') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgSqZero" class="btn-ghost-sm highlight">⚠️ Overfit Squiggle (λ = 0)</button>
          <button type="button" id="rgSqSweet" class="btn-step-hero" style="flex:0 1 auto; padding:7px 13px;">✨ Regularize Squiggle! (λ = 2.5)</button>
          <button type="button" id="rgSqHigh" class="btn-ghost-sm">Heavy Penalty (λ = 8.0)</button>
        </div>
        <div class="manim-caption">Watch the Blue New Data error bars shrink dramatically when Regularization tames the squiggle!</div>
      `;
      document.getElementById('rgSqZero')?.addEventListener('click', () => {
        this.lockOptimal = true;
        this.setLambda(0);
      });
      document.getElementById('rgSqSweet')?.addEventListener('click', () => {
        this.lockOptimal = true;
        this.setLambda(2.5);
      });
      document.getElementById('rgSqHigh')?.addEventListener('click', () => {
        this.lockOptimal = true;
        this.setLambda(8.0);
      });
    } else if (ch.calloutType === 'ridge_intro') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgLineBlack" class="btn-ghost-sm highlight">Steep Black Line: 0 + 1×1.3² = 1.69</button>
          <button type="button" id="rgLineGreen" class="btn-ghost-sm">★ Ridge Green Line: 0.4 + 1×0.6² = 0.76</button>
        </div>
        <div class="manim-caption">Click between the two lines above — or grab &amp; tilt the line directly on the top-left plot!</div>
      `;
      document.getElementById('rgLineBlack')?.addEventListener('click', () => {
        this.leftMode = 'line_split';
        this.lockOptimal = false;
        this.targetLambda = 1;
        this.targetIntercept = 0.4;
        this.targetSlope = 1.3;
        this.els.stepBadge.textContent = 'Black OLS Line';
        this._syncChips();
      });
      document.getElementById('rgLineGreen')?.addEventListener('click', () => {
        this.leftMode = 'line_split';
        this.lockOptimal = false;
        this.targetLambda = 1;
        this.targetIntercept = 1.2;
        this.targetSlope = 0.6;
        this.els.stepBadge.textContent = 'Green Line (m=0.6)';
        this._syncChips();
      });
    } else if (ch.calloutType === 'lambda_cv_gd') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgLam0" class="btn-ghost-sm">λ = 0</button>
          <button type="button" id="rgLam1" class="btn-ghost-sm highlight">★ λ = 1 (Best CV!)</button>
          <button type="button" id="rgLam2" class="btn-ghost-sm">λ = 2</button>
          <button type="button" id="rgLam3" class="btn-ghost-sm">λ = 3</button>
          <button type="button" id="rgLamInf" class="btn-ghost-sm">λ = 40 (→ Mean 1.80!)</button>
        </div>
        <div class="manim-caption">Click <strong>⚡ Step GD (+1)</strong> or <strong>▶ Auto GD</strong> below to watch Gradient Descent optimize from OLS to Ridge!</div>
      `;
      const applyL = (lv) => {
        this.leftMode = 'line_split';
        this.lockOptimal = true;
        this.setLambda(lv);
      };
      document.getElementById('rgLam0')?.addEventListener('click', () => applyL(0));
      document.getElementById('rgLam1')?.addEventListener('click', () => applyL(1));
      document.getElementById('rgLam2')?.addEventListener('click', () => applyL(2));
      document.getElementById('rgLam3')?.addEventListener('click', () => applyL(3));
      document.getElementById('rgLamInf')?.addEventListener('click', () => applyL(40));
    } else if (ch.calloutType === 'multi_swallow' || ch.calloutType === 'lasso_vs_ridge') {
      const extraLassoBtn =
        ch.calloutType === 'lasso_vs_ridge'
          ? `<button type="button" id="rgLasso10vs13" class="btn-ghost-sm">📐 Compare 1.30 vs. 1.00 (2-Pt)</button>`
          : '';
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgSwRidge" class="btn-ghost-sm">Ridge (L2: Swallow ≠ 0)</button>
          <button type="button" id="rgSwLasso" class="btn-ghost-sm">★ Lasso (L1: Zeroes Swallow!)</button>
          <button type="button" id="rgSwElastic" class="btn-ghost-sm">Elastic Net (Both!)</button>
          ${extraLassoBtn}
        </div>
        <div class="manim-caption">Click <strong>slope_a (Swallow)</strong> on the plot or toggle Ridge vs. Lasso to see Swallow crossed out at λ ≥ 0.9!</div>
      `;
      document.getElementById('rgSwRidge')?.addEventListener('click', () => {
        this.leftMode = 'multi_swallow';
        this.rightMode = 'cv_lambda';
        this._syncSliderBounds();
        this.setRegType('ridge');
        if (this.targetLambda < 1) this.setLambda(4);
      });
      document.getElementById('rgSwLasso')?.addEventListener('click', () => {
        this.leftMode = 'multi_swallow';
        this.rightMode = 'cv_lambda';
        this._syncSliderBounds();
        this.setRegType('lasso');
        if (this.targetLambda < 1) this.setLambda(2);
      });
      document.getElementById('rgSwElastic')?.addEventListener('click', () => {
        this.leftMode = 'multi_swallow';
        this.rightMode = 'cv_lambda';
        this._syncSliderBounds();
        this.setRegType('elastic');
        if (this.targetLambda < 1.8) this.setLambda(2.5);
      });
      document.getElementById('rgLasso10vs13')?.addEventListener('click', () => {
        this.leftMode = 'line_split';
        this.rightMode = 'objective_slope';
        this.regType = 'lasso';
        this.lockOptimal = false;
        this._syncSliderBounds();
        this.targetLambda = 1.0;
        this.displayLambda = 1.0;
        this.targetIntercept = 1.2;
        this.targetSlope = 0.6;
        this.els.stepBadge.textContent = 'Lasso 1.00 vs 1.30';
        this._syncChips();
      });
    } else if (ch.calloutType === 'ridge_parabolas') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgBuildDots" class="btn-ghost-sm">Step Slope Dots (0→0.8)</button>
          <button type="button" id="rgP0" class="btn-ghost-sm">λ=0 (0.44)</button>
          <button type="button" id="rgP10" class="btn-ghost-sm highlight">λ=10 (0.34)</button>
          <button type="button" id="rgP20" class="btn-ghost-sm">λ=20 (0.28)</button>
          <button type="button" id="rgP40" class="btn-ghost-sm">λ=40 (0.21)</button>
          <button type="button" id="rgP400" class="btn-ghost-sm">🔥 λ=400 (0.036 &gt; 0!)</button>
        </div>
        <div class="manim-caption">Click <strong>🔥 λ=400</strong>: even under a massive penalty, Ridge’s smooth red parabola still has m* = 0.036 &gt; 0!</div>
      `;
      document.getElementById('rgBuildDots')?.addEventListener('click', () => {
        const slopes = [0.0, 0.2, 0.4, 0.6, 0.8];
        this.leftMode = 'fan_4pt';
        this.rightMode = 'objective_slope';
        this.revealedSlopeDots = this.revealedSlopeDots === null ? 1 : (this.revealedSlopeDots % 5) + 1;
        this.showLambdaFamily = false;
        this.showLambda400 = false;
        this.targetLambda = 0;
        this.displayLambda = 0;
        this.lockOptimal = false;
        const sm = slopes[this.revealedSlopeDots - 1];
        this.targetSlope = sm;
        this.els.stepBadge.textContent = `Slope Dot ${this.revealedSlopeDots}/5 (m=${sm})`;
        this._syncChips();
      });
      const pickP = (lv, l400 = false) => {
        this.regType = 'ridge';
        this.leftMode = 'fan_4pt';
        this.rightMode = 'objective_slope';
        this.revealedSlopeDots = null;
        this.showLambdaFamily = true;
        this.showLambda400 = l400;
        this.lockOptimal = true;
        this._syncSliderBounds();
        this.setLambda(lv);
      };
      document.getElementById('rgP0')?.addEventListener('click', () => pickP(0));
      document.getElementById('rgP10')?.addEventListener('click', () => pickP(10));
      document.getElementById('rgP20')?.addEventListener('click', () => pickP(20));
      document.getElementById('rgP40')?.addEventListener('click', () => pickP(40));
      document.getElementById('rgP400')?.addEventListener('click', () => pickP(400, true));
    } else if (ch.calloutType === 'lasso_kink') {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgK0" class="btn-ghost-sm">λ = 0 (m* = 0.44)</button>
          <button type="button" id="rgK10" class="btn-ghost-sm">λ = 10 (m* = 0.30)</button>
          <button type="button" id="rgK20" class="btn-ghost-sm">λ = 20 (m* = 0.16)</button>
          <button type="button" id="rgK40" class="btn-ghost-sm highlight">★ λ = 40 (Kink = Min → m* = 0.000!)</button>
        </div>
        <div class="manim-caption">Step through λ = 0 → 10 → 20 → 40 and watch the sharp V-kink at Slope = 0 become the global minimum!</div>
      `;
      const pickK = (lv) => {
        this.regType = 'lasso';
        this.leftMode = 'fan_4pt';
        this.rightMode = 'objective_slope';
        this.showLambdaFamily = true;
        this.showLambda400 = false;
        this.lockOptimal = true;
        this._syncSliderBounds();
        this.setLambda(lv);
      };
      document.getElementById('rgK0')?.addEventListener('click', () => pickK(0));
      document.getElementById('rgK10')?.addEventListener('click', () => pickK(10));
      document.getElementById('rgK20')?.addEventListener('click', () => pickK(20));
      document.getElementById('rgK40')?.addEventListener('click', () => pickK(40));
    } else {
      box.innerHTML = `
        <div class="callout-actions">
          <button type="button" id="rgSbBelow" class="btn-ghost-sm">Test λ = 15 (Both &gt; 0)</button>
          <button type="button" id="rgSbZero" class="btn-ghost-sm highlight">★ Test λ = 35 (Lasso = 0.000, Ridge = 0.223!)</button>
        </div>
        <div class="manim-caption">Toggle <strong>Ridge (L2)</strong> vs. <strong>Lasso (L1)</strong> vs. <strong>Elastic Net</strong> or drag λ across 31.7!</div>
      `;
      document.getElementById('rgSbBelow')?.addEventListener('click', () => {
        this.leftMode = 'fan_4pt';
        this.rightMode = 'objective_dual';
        this.lockOptimal = true;
        this.setLambda(15);
      });
      document.getElementById('rgSbZero')?.addEventListener('click', () => {
        this.leftMode = 'fan_4pt';
        this.rightMode = 'objective_dual';
        this.lockOptimal = true;
        this.setLambda(35);
      });
    }
  }

  // =========================================================================
  // 60FPS ANIMATION & RENDER LOOP
  // =========================================================================
  tick(dt) {
    if (!this.isActive) return;

    if (this.isAutoStepping) {
      this.autoTimer += dt;
      if (this.autoTimer >= 0.13) {
        this.autoTimer = 0;
        this.takeGDStep(1);

        if (this.leftMode === 'squiggle') {
          const targetScale = 1 / (1 + 1.4 * this.targetLambda);
          if (Math.abs((this.squiggleWiggleScale ?? targetScale) - targetScale) < 0.01) {
            this.squiggleWiggleScale = null;
            this.lockOptimal = true;
            this.stopAutoStep();
          }
        } else if (this.leftMode === 'multi_swallow') {
          const targetM = computeMultiFeatureParams(this.targetLambda, this.regType, this.elasticAlpha).features.map((f) => f.slope);
          if (this.customMultiSlopes && this.customMultiSlopes.every((v, i) => Math.abs(v - targetM[i]) < 0.003)) {
            this.customMultiSlopes = null;
            this.lockOptimal = true;
            this.stopAutoStep();
          }
        } else {
          const opt = this._computeCurrentOptimalLine(this.targetLambda);
          if (Math.abs(this.targetSlope - opt.m) < 0.003 && Math.abs(this.targetIntercept - opt.b) < 0.005) {
            this.targetSlope = opt.m;
            this.targetIntercept = opt.b;
            this.lockOptimal = true;
            this.stopAutoStep();
          }
        }
        this._syncChips();
      }
    }

    const ease = 1 - Math.exp(-13 * dt);
    this.displayLambda += (this.targetLambda - this.displayLambda) * ease;
    if (Math.abs(this.targetLambda - this.displayLambda) < 1e-4) this.displayLambda = this.targetLambda;

    this.displaySlope += (this.targetSlope - this.displaySlope) * ease;
    if (Math.abs(this.targetSlope - this.displaySlope) < 1e-4) this.displaySlope = this.targetSlope;

    this.displayIntercept += (this.targetIntercept - this.displayIntercept) * ease;
    if (Math.abs(this.targetIntercept - this.displayIntercept) < 1e-4) this.displayIntercept = this.targetIntercept;

    const optLine = this._computeCurrentOptimalLine(this.displayLambda);
    const activePts = this.leftMode === 'fan_4pt' ? FOUR_POINT_KINK_DATA.points : FIVE_PERSON_SPLIT.train;
    const olsRef =
      this.leftMode === 'fan_4pt'
        ? { b: FOUR_POINT_KINK_DATA.b0, m: solveKinkOptimalSlope(0, 'ridge') }
        : { b: 0.4, m: 1.3 };

    const scoreStats = computeRegularizedScore(
      activePts,
      this.displayIntercept,
      this.displaySlope,
      this.displayLambda,
      this.regType,
      this.elasticAlpha
    );
    const squiggleStats = computeSquiggleMetrics(this.displayLambda, this.regType, this.squiggleWiggleScale);

    // 100% Cohesive Mode-Aware Readouts Across Topbar, Sliders, Badge & Dock Inspector!
    if (this.leftMode === 'squiggle') {
      this.els.topSummary.innerHTML =
        `Train SSR = <span class="val-b">${squiggleStats.trainSSR.toFixed(2)}</span>` +
        ` &nbsp;|&nbsp; New Test SSR = <span class="val-m">${squiggleStats.testSSR.toFixed(2)}</span>`;
      this.els.breakdownTitle.textContent = 'Bias vs. Variance Breakdown (Click Either Bar!)';
      this.els.zeroBadge.textContent = `Test = ${squiggleStats.testSSR.toFixed(2)}`;
      this.els.zeroBadge.classList.toggle('converged', squiggleStats.testSSR < 0.65);
      this.els.inspectorLine.innerHTML = `
        <span><strong>${this.regType.toUpperCase()}</strong> · λ:<strong>${this.displayLambda.toFixed(1)}</strong> · Train SSR:<strong>${squiggleStats.trainSSR.toFixed(2)}</strong></span>
        <span>New Test SSR = <strong class="val-m">${squiggleStats.testSSR.toFixed(2)}</strong></span>
      `;
    } else if (this.leftMode === 'multi_swallow') {
      const mStats = computeMultiFeatureParams(
        this.displayLambda,
        this.regType,
        this.elasticAlpha,
        this.customMultiSlopes
      );
      const swSlope = mStats.features[2].slope;
      const swZero = mStats.features[2].isZero;
      this.els.topSummary.innerHTML =
        `Swallow slopeₐ = <span class="val-b">${swSlope.toFixed(3)}</span>` +
        ` &nbsp;|&nbsp; Score = <span class="val-j">${mStats.total.toFixed(2)}</span>`;
      this.els.breakdownTitle.textContent = 'Multi-Slope Equation & Feature Elimination';
      this.els.zeroBadge.textContent = swZero ? '★ Swallow = 0!' : `slopeₐ = ${swSlope.toFixed(3)}`;
      this.els.zeroBadge.classList.toggle('converged', swZero);
      this.els.inspectorLine.innerHTML = `
        <span><strong>${this.regType.toUpperCase()}</strong> · λ:<strong>${this.displayLambda.toFixed(1)}</strong> · Wt:<strong>${mStats.features[0].slope.toFixed(2)}</strong> · Shoe:<strong>${mStats.features[1].slope.toFixed(2)}</strong> · Swal:<strong class="val-b">${swSlope.toFixed(3)}</strong></span>
        <span>Score = <strong class="val-j">${mStats.total.toFixed(2)}</strong></span>
      `;
    } else {
      this.els.topSummary.innerHTML =
        `SSR = <span class="val-m">${scoreStats.ssr.toFixed(2)}</span>` +
        ` + Pen = <span class="val-j">${scoreStats.penalty.toFixed(2)}</span>` +
        ` → Score = <span class="val-r2">${scoreStats.total.toFixed(2)}</span>`;
      this.els.breakdownTitle.textContent = 'OLS vs. Regularized Score Breakdown';
      const isExactZero = Math.abs(this.displaySlope) < 1e-4;
      this.els.zeroBadge.textContent = isExactZero ? '★ m = 0.000!' : `m* = ${optLine.m.toFixed(3)}`;
      this.els.zeroBadge.classList.toggle('converged', isExactZero);
      this.els.inspectorLine.innerHTML = `
        <span><strong>${this.regType.toUpperCase()}</strong> · λ:<strong>${this.displayLambda.toFixed(1)}</strong> · b:<strong>${this.displayIntercept.toFixed(2)}</strong> · m:<strong class="val-m">${this.displaySlope.toFixed(3)}</strong></span>
        <span>Score = <strong class="val-j">${scoreStats.total.toFixed(2)}</strong></span>
      `;
    }

    if (document.activeElement !== this.els.sliderLambda) {
      this.els.sliderLambda.value = this.displayLambda.toFixed(2);
    }
    if (document.activeElement !== this.els.sliderSlope) {
      this.els.sliderSlope.value = this.displaySlope.toFixed(3);
    }
    this.els.readoutLambda.textContent = `λ = ${this.displayLambda.toFixed(2)}`;
    this.els.readoutSlope.textContent = `m = ${this.displaySlope.toFixed(3)}`;

    // 1. Render Top-Left Fit / Squiggle / Swallow / 4-Pt Canvas
    this.fitRenderer.render({
      mode: this.leftMode,
      lambda: this.displayLambda,
      regType: this.regType,
      elasticAlpha: this.elasticAlpha,
      wiggleScale: this.squiggleWiggleScale,
      customMultiSlopes: this.customMultiSlopes,
      candidateB: this.displayIntercept,
      candidateM: this.displaySlope,
      optimalLine: optLine,
      showTestPoints: this.showTestPoints,
      showResiduals: this.showResiduals,
      showLambdaFamily: this.showLambdaFamily,
      showLambda400: this.showLambda400
    });

    // 2. Render Bottom-Left Breakdown Canvas
    this.breakdownRenderer.render({
      mode: this.leftMode,
      lambda: this.displayLambda,
      regType: this.regType,
      elasticAlpha: this.elasticAlpha,
      customMultiSlopes: this.customMultiSlopes,
      candidateB: this.displayIntercept,
      candidateM: this.displaySlope,
      olsRef,
      trainPts: activePts,
      squiggleStats,
      testSSR_OLS: computeLineSSR(FIVE_PERSON_SPLIT.test, 0.4, 1.3),
      testSSR_Cand: computeLineSSR(FIVE_PERSON_SPLIT.test, this.displayIntercept, this.displaySlope)
    });

    // 3. Render Right Objective / Kink / Cross-Validation Canvas
    this.objRenderer.render({
      leftMode: this.leftMode,
      rightMode: this.rightMode,
      regType: this.regType,
      elasticAlpha: this.elasticAlpha,
      lambda: this.displayLambda,
      candidateM: this.displaySlope,
      showLambdaFamily: this.showLambdaFamily,
      showLambda400: this.showLambda400,
      revealedSlopeDots: this.revealedSlopeDots
    });

    // 4. Render Mode-Aware Bottom-Right Shrinkage / CV Sparkline
    this.shrinkRenderer.render({
      leftMode: this.leftMode,
      regType: this.regType,
      lambda: this.displayLambda,
      maxLambda: this._getMaxSliderLambda()
    });
  }
}
