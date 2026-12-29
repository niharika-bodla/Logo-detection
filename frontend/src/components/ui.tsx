import type { ReactNode } from "react";
import type { Analysis, ApiError } from "../lib/api";

export function Card({ title, subtitle, actions, children, className = "" }: { title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-xl border border-line bg-white p-5 shadow-sm ${className}`}>
      {(title || actions) && (
        <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-base font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-sm text-ink-2">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-white px-4 py-3">
      <div className="text-xs font-medium uppercase tracking-wide text-muted">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-ink">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-ink-2">{hint}</div>}
    </div>
  );
}

const TONES = {
  info: "border-sky-200 bg-sky-50 text-sky-900",
  warn: "border-amber-300 bg-amber-50 text-amber-950",
  error: "border-red-300 bg-red-50 text-red-900",
  ok: "border-emerald-300 bg-emerald-50 text-emerald-950",
  neutral: "border-line bg-slate-50 text-ink",
};

export function Notice({ tone = "info", title, children }: { tone?: keyof typeof TONES; title?: ReactNode; children?: ReactNode }) {
  return (
    <div role={tone === "error" ? "alert" : "note"} className={`rounded-lg border px-4 py-3 text-sm ${TONES[tone]}`}>
      {title && <div className="font-semibold">{title}</div>}
      {children && <div className={title ? "mt-1" : ""}>{children}</div>}
    </div>
  );
}

export function ErrorNotice({ error, what }: { error: ApiError; what?: string }) {
  return (
    <Notice tone="error" title={what ? `Could not load ${what}` : "Request failed"}>
      {error.message} <span className="font-mono text-xs opacity-75">({error.code})</span>
    </Notice>
  );
}

export function Spinner({ label = "Loading…" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 text-sm text-ink-2">
      <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-accent" aria-hidden />
      {label}
    </div>
  );
}

export function Pill({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "accent" | "warn" | "muted" }) {
  const t = { neutral: "bg-slate-100 text-ink", accent: "bg-accent-soft text-teal-900", warn: "bg-amber-100 text-amber-950", muted: "bg-slate-100 text-muted" }[tone];
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${t}`}>{children}</span>;
}

const VERDICT = {
  REAL_LIKE: { label: "Real-like", icon: "✓", cls: "border-sky-300 bg-sky-50 text-sky-950" },
  FAKE_LIKE: { label: "Fake-like", icon: "!", cls: "border-red-300 bg-red-50 text-red-950" },
  INCONCLUSIVE: { label: "Inconclusive — manual verification required", icon: "?", cls: "border-amber-300 bg-amber-50 text-amber-950" },
} as const;

export function VerdictBadge({ verdict, large = false }: { verdict: Analysis["verdict"]; large?: boolean }) {
  const v = VERDICT[verdict];
  return (
    <span className={`inline-flex items-center gap-2 rounded-lg border font-semibold ${v.cls} ${large ? "px-4 py-2 text-lg" : "px-2 py-0.5 text-sm"}`}>
      <span aria-hidden className={`inline-flex items-center justify-center rounded-full border border-current ${large ? "h-6 w-6 text-sm" : "h-4 w-4 text-[10px]"}`}>
        {v.icon}
      </span>
      {v.label}
    </span>
  );
}

/** Probability of "fake" on a 0-1 track with the abstention band around 0.5 marked. */
export function ProbabilityBar({ pFake, tau, muted = false }: { pFake: number; tau: number; muted?: boolean }) {
  const lo = (1 - tau) * 100;
  const hi = tau * 100;
  return (
    <div>
      <div className="relative h-3 rounded-full bg-slate-200" role="img" aria-label={`Calibrated probability of fake: ${(pFake * 100).toFixed(1)} percent; inconclusive band ${lo.toFixed(0)} to ${hi.toFixed(0)} percent.`}>
        <div className="absolute inset-y-0 rounded-full bg-amber-200" style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
        <div className={`absolute top-1/2 h-5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded ${muted ? "bg-slate-400" : "bg-navy-900"}`} style={{ left: `${pFake * 100}%` }} />
      </div>
      <div className="mt-1 flex justify-between text-xs text-muted">
        <span>0 · real</span>
        <span>inconclusive band {lo.toFixed(0)}–{hi.toFixed(0)}%</span>
        <span>fake · 1</span>
      </div>
    </div>
  );
}

export function KeyValues({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm">
      {rows.map(([k, v], i) => (
        <div key={i} className="contents">
          <dt className="text-ink-2">{k}</dt>
          <dd className="min-w-0 break-words text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Table({ head, rows, caption }: { head: ReactNode[]; rows: ReactNode[][]; caption?: string }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-line">
      <table className="w-full min-w-max text-left text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead className="bg-slate-50 text-xs uppercase tracking-wide text-ink-2">
          <tr>
            {head.map((h, i) => (
              <th key={i} scope="col" className="px-3 py-2 font-semibold">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="tabular divide-y divide-line">
          {rows.map((r, i) => (
            <tr key={i} className="hover:bg-slate-50">
              {r.map((c, j) => (
                <td key={j} className="px-3 py-2 align-top">
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
