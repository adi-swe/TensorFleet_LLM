import {
  Activity,
  Boxes,
  Server,
  CheckCircle2,
  ArrowLeft,
  ArrowRight,
  ChevronRight,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
} from "recharts";
import { fmt, Panel, grid, axis, Status } from "./shared";
import type { Campaign, Trial } from "./types";
const good = (t: Trial) => t.valid_overlap && t.jobs.length === t.concurrency;
const median = (xs: number[]) => {
  const a = xs.sort((a, b) => a - b);
  return a.length
    ? (a[Math.floor(a.length / 2)] + a[Math.floor((a.length - 1) / 2)]) / 2
    : null;
};
export function Overview({
  data,
  params,
}: {
  data: Campaign;
  params: URLSearchParams;
}) {
  const all = data.trials,
    valid = all.filter(good),
    n = params.get("jobs") || "";
  const groups = data.requested_jobs.map((k) => {
    const rows = valid.filter((t) => t.concurrency === k);
    return {
      label: k + " job" + (k === 1 ? "" : "s"),
      speed: median(rows.map((t) => t.steps_per_second)),
      time: median(rows.map((t) => t.makespan_seconds)),
      count: rows.length,
    };
  });
  const best = groups
    .filter((g) => g.speed != null)
    .sort((a, b) => b.speed! - a.speed!)[0];
  const cards = [
    [
      Boxes,
      "Trials recorded",
      all.length,
      valid.length + (valid.length === 1 ? " valid trial" : " valid trials"),
    ],
    [
      Server,
      "Training jobs",
      all.reduce((s, t) => s + t.jobs.length, 0),
      data.steps_per_job + " steps per job",
    ],
    [
      Activity,
      "Best median throughput",
      fmt(best?.speed, 1),
      best ? "steps/s · " + best.label : "No valid trials",
    ],
    [
      CheckCircle2,
      "Overlap checks",
      valid.filter((t) => t.concurrency > 1).length +
        " / " +
        all.filter((t) => t.concurrency > 1).length,
      "Multi-job trials passed",
    ],
  ] as const;
  const choice = params.get("trial");
  const selected = all.find((t) => t.directory === choice);
  if (selected) return <Timeline trial={selected} params={params} />;
  return (
    <>
      <div className="stats">
        {cards.map(([Icon, label, val, note]) => (
          <section className="card stat" key={label}>
            <div>
              <Icon size={17} />
              {label}
            </div>
            <b>{val}</b>
            <small>{note}</small>
          </section>
        ))}
      </div>
      <div className="plots">
        {(["speed", "time"] as const).map((key) => (
          <Panel
            key={key}
            title={key === "speed" ? "Median throughput" : "Median makespan"}
            unit={key === "speed" ? "steps/s" : "seconds"}
          >
            <ResponsiveContainer width="100%" height={206}>
              <BarChart
                data={groups}
                margin={{ top: 21, right: 10, bottom: 3, left: 0 }}
              >
                {grid}
                <XAxis dataKey="label" {...axis} />
                <YAxis width={45} {...axis} />
                <Tooltip cursor={{ fill: "#f5f6fb" }} />
                <Bar
                  dataKey={key}
                  name={key === "speed" ? "Steps/s" : "Seconds"}
                  radius={[6, 6, 0, 0]}
                  maxBarSize={76}
                  isAnimationActive={false}
                  label={{
                    position: "top",
                    fontSize: 12,
                    fill: "#303951",
                    formatter: (v: unknown) =>
                      typeof v === "number" ? fmt(v, 2) : "",
                  }}
                >
                  {groups.map((g) => (
                    <Cell
                      key={g.label}
                      fill={key === "speed" ? "#6655df" : "#109f96"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </Panel>
        ))}
      </div>
      <details>
        <summary>Median values and sample sizes · valid trials only</summary>
        <table>
          <thead>
            <tr>
              <th>Jobs</th>
              <th>Valid / recorded</th>
              <th>Steps/s</th>
              <th>Seconds</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((g, i) => (
              <tr key={g.label}>
                <td>{g.label}</td>
                <td>
                  {g.count} /{" "}
                  {
                    all.filter((t) => t.concurrency === data.requested_jobs[i])
                      .length
                  }
                </td>
                <td>{fmt(g.speed)}</td>
                <td>{fmt(g.time)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <section className="card">
        <h2>
          Trial breakdown
          <select
            aria-label="Filter trials"
            value={n}
            onChange={(e) => {
              params.set("jobs", e.target.value);
              location.search = params.toString();
            }}
          >
            <option value="">All job counts</option>
            {data.requested_jobs.map((k) => (
              <option key={k} value={k}>
                {k} jobs
              </option>
            ))}
          </select>
        </h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Trial",
                  "Jobs",
                  "Steps/s",
                  "Makespan",
                  "Host CPU",
                  "Peak memory",
                  "Overlap",
                  "",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {all.map((t, i) =>
                n && Number(n) !== t.concurrency ? null : (
                  <tr key={i}>
                    <td>
                      <a
                        href={
                          "?" +
                          params +
                          "&trial=" +
                          encodeURIComponent(t.directory)
                        }
                      >
                        Trial {String(i + 1).padStart(2, "0")}
                      </a>
                    </td>
                    <td>{t.concurrency}</td>
                    <td>{fmt(t.steps_per_second)}</td>
                    <td>{fmt(t.makespan_seconds)} s</td>
                    <td>
                      {t.host_cpu_percent == null
                        ? "—"
                        : fmt(t.host_cpu_percent, 1) + "%"}
                    </td>
                    <td>
                      {t.peak_host_memory_percent == null
                        ? "—"
                        : fmt(t.peak_host_memory_percent, 1) + "%"}
                    </td>
                    <td>
                      {!good(t) ? (
                        <Status value="Excluded · invalid overlap" />
                      ) : t.concurrency === 1 ? (
                        "Baseline"
                      ) : (
                        fmt(t.common_loop_seconds) + " s"
                      )}
                    </td>
                    <td>
                      <ChevronRight size={16} />
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
function Resources({ trial }: { trial: Trial }) {
  const counters = trial.cgroup_memory;
  const signals = [
    ["Pages scanned during direct reclaim", counters?.pgscan_direct],
    ["High limit events", counters?.high],
    ["Hard limit events", counters?.max],
    ["Out-of-memory events", counters?.oom],
    ["Out-of-memory kills", counters?.oom_kill],
    ["Some tasks stalled (µs)", counters?.some_stall_us],
    ["All tasks stalled (µs)", counters?.full_stall_us],
  ] as const;
  return (
    <div className="plots">
      <section className="card">
        <h2>Checkpoint writes</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Job</th>
                <th>Saves</th>
                <th>Bytes written</th>
              </tr>
            </thead>
            <tbody>
              {trial.jobs.map((j) => (
                <tr key={j.job}>
                  <td>{j.job}</td>
                  <td>{j.checkpoint_count ?? "—"}</td>
                  <td>{j.checkpoint_bytes?.toLocaleString("en-US") ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Serialized bytes across all saves, including replaced checkpoints.
        </p>
      </section>
      <section className="card">
        <h2>
          Memory pressure<small>Linux cgroup · trial totals</small>
        </h2>
        {counters ? (
          <table className="pressure">
            <tbody>
              {signals.map(([label, value]) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>{value?.toLocaleString("en-US") ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p>No memory pressure counters recorded.</p>
        )}
        <p>Unavailable readings appear as a dash.</p>
      </section>
    </div>
  );
}
function Timeline({
  trial: t,
  params,
}: {
  trial: Trial;
  params: URLSearchParams;
}) {
  const start = Math.min(...t.jobs.map((j) => j.start_ns)),
    end = Math.max(...t.jobs.map((j) => j.end_ns));
  const common = Math.max(...t.jobs.map((j) => j.loop_start_ns));
  const pct = (ns: number) => (100 * ns) / (end - start) + "%";
  const back = new URLSearchParams(params);
  back.delete("trial");
  return (
    <>
      <a href={"?" + back}>
        <ArrowLeft size={16} /> All trials
      </a>
      <section className="card timeline">
        <h2>
          {t.directory}
          <small>{fmt(t.makespan_seconds)} s makespan</small>
        </h2>
        <p>
          Training in purple · shared interval in teal · startup and teardown in
          gray
        </p>
        {t.jobs.map((j) => (
          <div key={j.job} className="job">
            {j.id ? (
              <a href={"?view=runs&id=" + j.id}>
                {j.job}
                <ArrowRight size={14} />
              </a>
            ) : (
              j.job
            )}
            <div className="track">
              {[
                [j.start_ns, j.end_ns, "#dfe3ed"],
                [j.loop_start_ns, j.loop_end_ns, "#6756dd"],
                [common, common + t.common_loop_seconds * 1e9, "#109f96"],
              ]
                .slice(0, t.concurrency === 1 ? 2 : 3)
                .map(([a, b, c]) => (
                  <i
                    key={c}
                    style={{
                      left: pct(+a - start),
                      width: pct(+b - +a),
                      background: String(c),
                    }}
                  />
                ))}
            </div>
            <span>
              {fmt((j.loop_start_ns - start) / 1e9)}–
              {fmt((j.loop_end_ns - start) / 1e9)} s training ·{" "}
              {fmt((j.end_ns - j.start_ns) / 1e9)} s total ·{" "}
              {fmt(j.checkpoint_seconds)} s checkpoints
            </span>
          </div>
        ))}
        <p>
          {!good(t)
            ? "Excluded from medians · invalid overlap"
            : t.concurrency === 1
              ? "Single-job baseline"
              : fmt(t.common_loop_seconds) + " seconds of shared training"}
        </p>
      </section>
      <Resources trial={t} />
    </>
  );
}
