import type { Analysis } from "./api";

// Opt-in, per-browser history. Stores result summaries only (no uploaded images or heatmaps).
const KEY = "logoguard.history.v1";
const OPT = "logoguard.history.optin";
const MAX = 50;

export type HistoryEntry = { id: string; savedAt: string; result: Analysis };

function read(): HistoryEntry[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]") as HistoryEntry[];
  } catch {
    return [];
  }
}

function write(entries: HistoryEntry[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(entries));
  } catch {
    /* storage unavailable: history silently stays empty */
  }
}

export function historyOptedIn(): boolean {
  try {
    return localStorage.getItem(OPT) === "1";
  } catch {
    return false;
  }
}

export function setHistoryOptIn(on: boolean) {
  try {
    localStorage.setItem(OPT, on ? "1" : "0");
    if (!on) localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}

export function slim(result: Analysis): Analysis {
  const explanation = { ...result.explanation };
  delete explanation.heatmap_png_base64;
  const ref = result.reference_comparison;
  const reference_comparison = ref && ref.available ? { ...ref, aligned_query_png_base64: null, difference_map_png_base64: null } : ref;
  return { ...result, explanation, reference_comparison };
}

export const loadHistory = () => read();

export function saveToHistory(result: Analysis) {
  if (!historyOptedIn()) return;
  write([{ id: result.analysis_id, savedAt: new Date().toISOString(), result: slim(result) }, ...read().filter((e) => e.id !== result.analysis_id)].slice(0, MAX));
}

export function deleteEntry(id: string) {
  write(read().filter((e) => e.id !== id));
}

export function clearHistory() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
