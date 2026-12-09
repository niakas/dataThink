import { useMemo, useState } from "react";
import type { Row } from "../api";

export interface Col {
  key: string;
  label: string;
  kind?: "pct" | "num" | "text";
  digits?: number;
  title?: string;
  /** đánh dấu ô "tốt" (vd IC > 0.03) */
  good?: (v: number) => boolean;
  bad?: (v: number) => boolean;
  render?: (row: Row) => React.ReactNode;
}

export function fmtCell(v: unknown, c: Pick<Col, "kind" | "digits">) {
  if (v == null || v === "" || (typeof v === "number" && Number.isNaN(v))) return "–";
  if (typeof v !== "number") return String(v);
  if (c.kind === "pct") return `${(100 * v).toFixed(c.digits ?? 1)}%`;
  return v.toFixed(c.digits ?? 4);
}

export default function DataTable({ rows, cols, initialSort, highlight }: {
  rows: Row[]; cols: Col[]; initialSort?: { key: string; desc: boolean }; highlight?: (r: Row) => boolean;
}) {
  const [sort, setSort] = useState(initialSort ?? { key: cols[0].key, desc: false });
  const sorted = useMemo(() => {
    const k = sort.key;
    return [...rows].sort((a, b) => {
      const x = a[k], y = b[k];
      if (x == null) return 1;
      if (y == null) return -1;
      const r = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
      return sort.desc ? -r : r;
    });
  }, [rows, sort]);

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c.key} title={c.title} className={c.kind === "text" ? "" : "num"}
                onClick={() => setSort({ key: c.key, desc: sort.key === c.key ? !sort.desc : c.kind !== "text" })}>
                {c.label}{sort.key === c.key ? (sort.desc ? " ▾" : " ▴") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r, i) => (
            <tr key={i} className={highlight?.(r) ? "hl" : ""}>
              {cols.map((c) => {
                const v = r[c.key];
                const cls = typeof v === "number" ? (c.good?.(v) ? "good" : c.bad?.(v) ? "bad" : "") : "";
                return (
                  <td key={c.key} className={`${c.kind === "text" ? "" : "num"} ${cls}`}>
                    {c.render ? c.render(r) : fmtCell(v, c)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
