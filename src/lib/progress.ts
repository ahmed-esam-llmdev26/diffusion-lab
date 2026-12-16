/** Local-only progress, preferences and experiment state. Nothing leaves the browser. */
export interface Prefs {
  theme: 'dark' | 'light';
  mode: 'student' | 'instructor';
  lang: 'en' | 'ar';
  visited: string[];
  quizzes: Record<string, { correct: number; total: number; done: boolean }>;
  bookmarks: string[];
}
const KEY = 'diffusion-lab/v1';
const DEFAULT: Prefs = { theme: 'dark', mode: 'student', lang: 'en', visited: [], quizzes: {}, bookmarks: [] };

export function loadPrefs(): Prefs {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { ...DEFAULT };
    return { ...DEFAULT, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT };
  }
}

export function savePrefs(p: Prefs) {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* storage may be unavailable in private mode */
  }
}

export function resetPrefs() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
