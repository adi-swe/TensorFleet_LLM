import { CartesianGrid } from "recharts";
export const fmt = (n: number | null | undefined, d = 2) =>
  n == null ? "—" : n.toFixed(d);
export function Status({ value }: { value: string }) {
  return (
    <span className={"badge " + (value === "Complete" ? "ok" : "warn")}>
      {value}
    </span>
  );
}
export function Panel({
  title,
  unit,
  children,
}: {
  title: string;
  unit: string;
  children: React.ReactNode;
}) {
  return (
    <section className="card plot">
      <h2>
        {title}
        <small>{unit}</small>
      </h2>
      {children}
    </section>
  );
}
export const grid = (
  <CartesianGrid vertical={false} stroke="#e8ebf3" strokeDasharray="4 4" />
);
export const axis = {
  axisLine: false,
  tickLine: false,
  fontSize: 12,
  tickMargin: 9,
  stroke: "#68748b",
};
