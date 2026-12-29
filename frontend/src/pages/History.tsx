import { useState } from "react";
import { Card, Notice, Table, VerdictBadge } from "../components/ui";
import { pct } from "../lib/api";
import { clearHistory, deleteEntry, historyOptedIn, loadHistory, setHistoryOptIn } from "../lib/history";
import { downloadReport } from "../lib/report";

export default function History() {
  const [optIn, setOptIn] = useState(historyOptedIn);
  const [entries, setEntries] = useState(loadHistory);

  function toggle(on: boolean) {
    setHistoryOptIn(on);
    setOptIn(on);
    setEntries(loadHistory());
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Reports &amp; History</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">
          Reports are generated in your browser from the real API result (Analyze page → “Download report” or “Print / save as PDF”). The server stores nothing. Local history is optional and lives only in this browser.
        </p>
      </header>
      <Card title="Local history (opt-in)">
        <label className="flex items-start gap-3 text-sm">
          <input type="checkbox" checked={optIn} onChange={(e) => toggle(e.target.checked)} className="mt-1" />
          <span>
            <span className="font-medium text-ink">Keep summaries of my analyses in this browser</span>
            <span className="block text-xs text-ink-2">Stores verdicts, probabilities, model version and timestamps (no images or heatmaps), up to 50 entries. Turning this off deletes the history.</span>
          </span>
        </label>
      </Card>
      {optIn && (
        <Card
          title={`Saved analyses (${entries.length})`}
          actions={
            entries.length > 0 && (
              <button type="button" onClick={() => { clearHistory(); setEntries([]); }} className="rounded-md border border-red-300 px-3 py-1.5 text-sm font-medium text-red-800 hover:bg-red-50">
                Delete all
              </button>
            )
          }
        >
          {entries.length === 0 ? (
            <Notice tone="neutral">No saved analyses yet. Run an analysis on the Analyze page.</Notice>
          ) : (
            <Table
              head={["When", "File", "Verdict", "P(fake)", "Model", ""]}
              rows={entries.map((e) => [
                new Date(e.savedAt).toLocaleString(),
                e.result.input.filename ?? "upload",
                <VerdictBadge key="v" verdict={e.result.verdict} />,
                e.result.probabilities ? pct(e.result.probabilities.fake) : "—",
                <span key="m" className="text-xs">{e.result.model.version}</span>,
                <span key="a" className="flex gap-2">
                  <button type="button" className="text-sm text-accent underline" onClick={() => void downloadReport(e.result)}>
                    Report
                  </button>
                  <button type="button" className="text-sm text-red-700 underline" onClick={() => { deleteEntry(e.id); setEntries(loadHistory()); }}>
                    Delete
                  </button>
                </span>,
              ])}
            />
          )}
        </Card>
      )}
    </div>
  );
}
