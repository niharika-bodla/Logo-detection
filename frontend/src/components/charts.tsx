import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

// Fixed categorical order (validated palette); text never uses series colours.
export const SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"];
const GRID = "#e1e0d9";
const AXIS = { stroke: "#c3c2b7", tick: { fill: "#64748b", fontSize: 12 } };
const OTHER = "#b8c2cf";

export type BarRow = { name: string; value: number; low?: number; high?: number; highlight?: boolean };

/** One metric per model; the highlighted row (served model) in slot 1, the rest recessive. */
export function MetricBars({ rows, label, domain = [0, 1] }: { rows: BarRow[]; label: string; domain?: [number, number] }) {
  const data = rows.map((r) => ({ ...r, err: r.low !== undefined && r.high !== undefined ? [r.value - r.low, r.high - r.value] : undefined }));
  return (
    <div style={{ height: rows.length * 36 + 48 }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 24, top: 4, bottom: 16 }}>
          <CartesianGrid horizontal={false} stroke={GRID} />
          <XAxis type="number" domain={domain} {...AXIS} label={{ value: label, position: "insideBottom", offset: -8, fill: "#475569", fontSize: 12 }} />
          <YAxis type="category" dataKey="name" width={190} {...AXIS} />
          <Tooltip formatter={(v) => (typeof v === "number" ? v.toFixed(4) : String(v))} />
          <Bar dataKey="value" name={label} radius={[0, 4, 4, 0]} barSize={14}>
            {data.map((r, i) => (
              <Cell key={i} fill={r.highlight ? SERIES[0] : OTHER} />
            ))}
            <ErrorBar dataKey="err" direction="x" stroke="#334155" width={6} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CurveChart({ points, xLabel, yLabel, diagonal = false, name }: { points: { x: number; y: number | null }[]; xLabel: string; yLabel: string; diagonal?: boolean; name: string }) {
  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{ left: 0, right: 16, top: 8, bottom: 20 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis type="number" dataKey="x" domain={[0, 1]} {...AXIS} label={{ value: xLabel, position: "insideBottom", offset: -10, fill: "#475569", fontSize: 12 }} />
          <YAxis type="number" domain={[0, 1]} {...AXIS} label={{ value: yLabel, angle: -90, position: "insideLeft", offset: 16, fill: "#475569", fontSize: 12 }} />
          <Tooltip formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))} labelFormatter={(x) => `${xLabel}: ${Number(x).toFixed(3)}`} />
          {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" />}
          <Line type="linear" dataKey="y" name={name} stroke={SERIES[0]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export type HistoryRow = { epoch: number; stage: string; train_loss: number; val_loss: number; train_acc: number; val_acc: number };

export function TrainingCurves({ history }: { history: HistoryRow[] }) {
  const boundary = history.find((h, i) => i > 0 && h.stage !== history[i - 1].stage)?.epoch;
  const panel = (keys: [string, string], label: string) => (
    <div className="h-56 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={history} margin={{ left: 0, right: 16, top: 8, bottom: 20 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="epoch" {...AXIS} label={{ value: "epoch", position: "insideBottom", offset: -10, fill: "#475569", fontSize: 12 }} />
          <YAxis {...AXIS} domain={["auto", "auto"]} label={{ value: label, angle: -90, position: "insideLeft", offset: 16, fill: "#475569", fontSize: 12 }} />
          <Tooltip formatter={(v) => (typeof v === "number" ? v.toFixed(4) : String(v))} />
          <Legend verticalAlign="top" height={24} />
          {boundary && <ReferenceLine x={boundary} stroke="#94a3b8" label={{ value: "fine-tune starts", position: "insideTopRight", fill: "#475569", fontSize: 11 }} />}
          <Line dataKey={keys[0]} name={`train ${label}`} stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey={keys[1]} name={`validation ${label}`} stroke={SERIES[1]} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {panel(["train_loss", "val_loss"], "loss")}
      {panel(["train_acc", "val_acc"], "accuracy")}
    </div>
  );
}

const RAMP = ["#f1f5fb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf"];

/** Rows = true class, columns = predicted class; shading = row share (single-hue ramp). */
export function ConfusionMatrix({ cm, labels = ["real", "fake"] }: { cm: number[][]; labels?: string[] }) {
  return (
    <table className="tabular border-separate border-spacing-1 text-sm">
      <caption className="sr-only">Confusion matrix: rows are true classes, columns predicted classes</caption>
      <thead>
        <tr>
          <th className="px-2 text-left text-xs font-medium text-muted">true ↓ / predicted →</th>
          {labels.map((l) => (
            <th key={l} scope="col" className="px-2 text-xs font-semibold text-ink-2">
              {l}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {cm.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return (
            <tr key={i}>
              <th scope="row" className="px-2 text-left text-xs font-semibold text-ink-2">
                {labels[i]}
              </th>
              {row.map((v, j) => {
                const share = v / total;
                const bg = RAMP[Math.min(RAMP.length - 1, Math.round(share * (RAMP.length - 1)))];
                return (
                  <td key={j} className="h-16 w-24 rounded-md text-center" style={{ background: bg, color: share > 0.55 ? "#fff" : "#0f172a" }}>
                    <div className="text-lg font-semibold">{v}</div>
                    <div className="text-xs opacity-90">{(share * 100).toFixed(1)}%</div>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function ColumnBars({ data, label, height = 180 }: { data: { name: string; value: number; color?: string }[]; label: string; height?: number }) {
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="name" {...AXIS} interval={0} />
          <YAxis {...AXIS} />
          <Tooltip formatter={(v) => (typeof v === "number" ? v.toFixed(4) : String(v))} />
          <Bar dataKey="value" name={label} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.color ?? SERIES[0]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
