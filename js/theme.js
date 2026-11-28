// Centralized Theme Manager (Defaults to Dark Mode, supports smooth Light/Dark switching)

const STORAGE_KEY = 'ml_visual_lab_theme';

let currentTheme = 'dark';

try {
  const saved = window.localStorage?.getItem(STORAGE_KEY);
  if (saved === 'light' || saved === 'dark') {
    currentTheme = saved;
  }
} catch (_) {
  currentTheme = 'dark';
}

// Apply immediately on module load (defaults to 'dark')
if (typeof document !== 'undefined') {
  document.documentElement.setAttribute('data-theme', currentTheme);
}

const listeners = new Set();

export function isLightMode() {
  return currentTheme === 'light';
}

export function getTheme() {
  return currentTheme;
}

export function setTheme(theme) {
  currentTheme = theme === 'light' ? 'light' : 'dark';
  if (typeof document !== 'undefined') {
    document.documentElement.setAttribute('data-theme', currentTheme);
  }
  try {
    window.localStorage?.setItem(STORAGE_KEY, currentTheme);
  } catch (_) {
    // Ignore storage errors in restricted environments
  }
  for (const fn of listeners) {
    fn(currentTheme);
  }
}

export function toggleTheme() {
  setTheme(currentTheme === 'dark' ? 'light' : 'dark');
  return currentTheme;
}

export function onThemeChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function getCanvasPalette() {
  if (currentTheme === 'light') {
    return {
      isLight: true,
      canvasBg: '#f8fafc',
      vignetteInner: 'rgba(59, 130, 246, 0.05)',
      vignetteOuter: 'rgba(248, 250, 252, 0)',
      gridStroke: 'rgba(15, 23, 42, 0.06)',
      axisStroke: 'rgba(51, 65, 85, 0.45)',
      tickText: '#475569',
      axisTitle: '#0f172a',
      mutedText: '#64748b',
      tooltipBg: 'rgba(255, 255, 255, 0.96)',
      tooltipBorder: 'rgba(15, 23, 42, 0.16)',
      tooltipPrimary: '#0f172a',
      tooltipSecondary: '#334155',
      pointCore: '#1e293b',
      pointRing: '#ffffff',
      lineExplore: '#2563eb',
      lineOptimum: '#d97706',
      nodeCardBg: '#ffffff',
      pillBg: 'rgba(255, 255, 255, 0.95)',
      pillSelectedBg: 'rgba(238, 242, 255, 0.98)'
    };
  }

  return {
    isLight: false,
    canvasBg: '#030407',
    vignetteInner: 'rgba(38, 56, 112, 0.10)',
    vignetteOuter: 'rgba(3, 4, 7, 0)',
    gridStroke: 'rgba(148, 163, 184, 0.06)',
    axisStroke: 'rgba(203, 213, 225, 0.42)',
    tickText: 'rgba(203, 213, 225, 0.78)',
    axisTitle: 'rgba(248, 250, 252, 0.92)',
    mutedText: 'rgba(148, 163, 184, 0.65)',
    tooltipBg: 'rgba(10, 14, 24, 0.94)',
    tooltipBorder: 'rgba(148, 163, 184, 0.35)',
    tooltipPrimary: '#f8fafc',
    tooltipSecondary: '#cbd5e1',
    pointCore: '#ffffff',
    pointRing: null,
    lineExplore: '#2e7cf6',
    lineOptimum: '#f5b65b',
    nodeCardBg: 'rgba(11, 16, 28, 0.96)',
    pillBg: 'rgba(9, 13, 24, 0.92)',
    pillSelectedBg: 'rgba(30, 41, 68, 0.96)'
  };
}
