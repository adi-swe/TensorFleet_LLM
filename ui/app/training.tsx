import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
import { fmt, Panel, grid, axis } from "./shared";
import type { Run, Step } from "./types";
export function Training({
  run,
  params,
}: {
  run: Run;
  params: URLSearchParams;
}) {
  const offset = Number(params.get("offset") || 0);
  const page = (i: number) => {
    const p = new URLSearchParams(params);
    p.set("offset", String(i));
    return "?" + p;
  };
  return (
    <>
      {run.skipped > 0 && <p>{run.skipped} unreadable records skipped</p>}
      <section className="card">
        <h2>
          Recovery history <small>{run.total} step records</small>
        </h2>
        {!run.events.length && <p>No completed attempts recorded.</p>}
        {run.events.map((e) => (
          <p key={e.attempt}>
            Attempt {e.attempt} · {fmt(e.elapsed_seconds)} s ·{" "}
            {e.failed ? "Failed" : "Completed"}{" "}
            {e.decision && " → " + e.decision.action}
          </p>
        ))}
      </section>
      <div className="plots">
        {(["loss", "tokens_per_second"] as const).map((key, i) => (
          <Panel
            key={key}
            title={i ? "Throughput" : "Training loss"}
            unit={i ? "tokens/s" : "loss"}
          >
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart
                data={run.steps}
                margin={{ top: 12, right: 18, bottom: 5 }}
              >
                {grid}
                <XAxis
                  {...axis}
                  dataKey={(s: Step) => s.attempt + "/" + s.step}
                />
                <YAxis
                  {...axis}
                  width={66}
                  domain={["auto", "auto"]}
                  tickFormatter={(v) => fmt(v, i ? 0 : 3)}
                />
                <Tooltip />
                <Area
                  dot={(props) =>
                    props.payload.checkpoint_seconds > 0 ? (
                      <circle
                        key={props.index}
                        cx={props.cx}
                        cy={props.cy}
                        r={3}
                        fill="#25345c"
                      />
                    ) : (
                      <g key={props.index} />
                    )
                  }
                  dataKey={key}
                  stroke={i ? "#109f96" : "#6655df"}
                  fill={i ? "#d8f6f0" : "#edeafe"}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </Panel>
        ))}
      </div>
      <p>Horizontal axis · attempt / step. Dots mark checkpoint writes.</p>
      <section className="card">
        <h2>
          Steps · {offset + Number(Boolean(run.steps.length))}–
          {offset + run.steps.length} of {run.total}
          {offset > 0 && <a href={page(offset - 250)}>Previous</a>}
          {offset + 250 < run.total && <a href={page(offset + 250)}>Next</a>}
        </h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["Attempt", "Step", "Loss", "Tokens/s", "Checkpoint"].map(
                  (k) => (
                    <th key={k}>{k}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {run.steps.map((s, i) => (
                <tr key={i}>
                  <td>{s.attempt}</td>
                  <td>{s.step}</td>
                  <td>{fmt(s.loss, 4)}</td>
                  <td>{fmt(s.tokens_per_second, 1)}</td>
                  <td>
                    {s.checkpoint_seconds
                      ? fmt(s.checkpoint_seconds * 1000, 1) + " ms"
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
