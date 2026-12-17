"use client";
import { useEffect, useState } from "react";
import {
  Layers,
  ChartNoAxesCombined,
  RefreshCw,
  ChevronRight,
  Activity,
  Database,
} from "lucide-react";
import type { Campaign, Run, Item } from "./types";
import { Status } from "./shared";
import { Training } from "./training";
import { Overview } from "./contention";
function selectExperiment(items: Item[], view: string, id: string | null) {
  const choices = items.filter((i) => i.campaign === (view === "contention"));
  if (id) return choices.find((i) => i.id === id);
  return (
    choices
      .filter((i) => i.status === "Complete")
      .sort((a, b) => (b.count ?? 0) - (a.count ?? 0))[0] ?? choices[0]
  );
}
export default function Home() {
  const [items, setItems] = useState<Item[]>([]),
    [info, setInfo] = useState<Campaign | Run>(),
    [error, setError] = useState(""),
    [updated, setUpdated] = useState(""),
    [search, setSearch] = useState("");
  const params = new URLSearchParams(
    typeof window === "undefined" ? "" : window.location.search,
  );
  const view = ["experiments", "runs"].includes(params.get("view") || "")
    ? params.get("view")!
    : "contention";
  const choices = items.filter((i) => i.campaign === (view === "contention"));
  const current = selectExperiment(items, view, params.get("id"));
  useEffect(() => {
    async function load() {
      const get = async (url: string) => {
        const r = await fetch(url, { cache: "no-store" });
        if (!r.ok)
          throw Error(
            "Unable to read experiment data. Check the report and refresh.",
          );
        return r.json();
      };
      const all: Item[] = await get("/api/experiments");
      setItems(all);
      const pick = selectExperiment(all, view, params.get("id"));
      if (view !== "experiments" && params.has("id") && !pick)
        throw Error(
          "Experiment unavailable. Open Experiments to select another report.",
        );
      setUpdated(new Date().toLocaleTimeString());
      if (view !== "experiments" && pick)
        setInfo(
          await get(
            "/api/experiments/" +
              pick.id +
              "?offset=" +
              (Number(params.get("offset")) || 0),
          ),
        );
    }
    load().catch((e) => setError(e.message));
  }, []);
  if (!updated && !error) return <main>Loading experiments…</main>;
  const listing = view === "experiments";
  if (current) params.set("id", current.id);
  return (
    <>
      <header>
        <nav>
          <strong>
            <Layers />
            TensorFleet
          </strong>
          {(
            [
              ["experiments", "Experiments", Database],
              ["contention", "Contention", ChartNoAxesCombined],
              ["runs", "Training runs", Activity],
            ] as const
          ).map(([v, label, I]) => (
            <a
              key={v}
              href={"?view=" + v}
              aria-current={view === v ? "page" : undefined}
            >
              <I size={17} />
              {label}
            </a>
          ))}
          <span className="local">Local workspace</span>
        </nav>
      </header>
      <main>
        <div className="top">
          <div>
            <div className="eyebrow">
              {listing
                ? "Workspace"
                : view === "runs"
                  ? "Training"
                  : "Benchmarks"}{" "}
              <ChevronRight size={14} />{" "}
              {listing
                ? "Experiment index"
                : view === "runs"
                  ? "Run details"
                  : "Shared capacity"}
            </div>
            <h1>
              {listing
                ? "Experiments"
                : view === "runs"
                  ? "Training runs"
                  : "Contention analysis"}
            </h1>
          </div>
          <div className="tools">
            <small>Updated {updated}</small>
            <button onClick={() => location.reload()}>
              <RefreshCw size={15} /> Refresh
            </button>
          </div>
        </div>
        {listing ? (
          <section className="card">
            <h2>
              {items.length} experiments{" "}
              <input
                type="search"
                placeholder="Search runs or campaigns"
                aria-label="Search experiments"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </h2>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {["Name", "Type", "Backend", "Status"].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {items
                    .filter((i) =>
                      [
                        i.name,
                        i.backend,
                        i.status,
                        i.campaign ? "contention" : "training",
                      ]
                        .join(" ")
                        .toLowerCase()
                        .includes(search.toLowerCase()),
                    )
                    .map((i) => (
                      <tr key={i.id}>
                        <td>
                          <a
                            href={
                              "?view=" +
                              (i.campaign ? "contention" : "runs") +
                              "&id=" +
                              i.id
                            }
                          >
                            {i.name}
                          </a>
                        </td>
                        <td>{i.campaign ? "Contention" : "Training"}</td>
                        <td>{i.backend}</td>
                        <td>
                          <Status value={i.status} />
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </section>
        ) : (
          current && (
            <div className="picker">
              <select
                aria-label="Experiment"
                value={current.id}
                onChange={(e) =>
                  (location.search = "view=" + view + "&id=" + e.target.value)
                }
              >
                {choices.map((i) => (
                  <option key={i.id} value={i.id}>
                    {i.name}
                  </option>
                ))}
              </select>
              <Status value={current.status} />
              <span className="badge">Measured</span>
              <small>
                {current.backend.toUpperCase()}{" "}
                {current.expected &&
                  " · " + current.count + " of " + current.expected + " trials"}
              </small>
            </div>
          )
        )}
        {error ? (
          <p role="alert">{error}</p>
        ) : !items.length || (!listing && !current) ? (
          <section className="card">
            <h2>No matching artifacts</h2>
            <p>Run a benchmark from the repository root, then refresh.</p>
            <p>
              <code>
                tensorfleet benchmark-contention --output runs/benchmark
              </code>
            </p>
            <p>
              <a href="?view=experiments">Browse experiments</a>
            </p>
          </section>
        ) : (
          info &&
          ("trials" in info ? (
            <Overview data={info} params={params} />
          ) : (
            <Training run={info} params={params} />
          ))
        )}
      </main>
    </>
  );
}
