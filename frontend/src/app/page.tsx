"use client";
import { useEffect, useState, useRef } from "react";
import {
  CloudUpload,
  ChevronLeft,
  ChevronRight,
  Shuffle,
  Info,
  ChevronDown,
  SlidersHorizontal,
} from "lucide-react";
import { UploadDialog, RequestPair } from "@/components/upload-dialog";
import { InspectorPanel } from "@/components/inspector-panel";
import { SpatialViewport } from "@/components/spatial-viewport";
import type { AnalyzeResponse, MetaResponse } from "@/lib/types";
const titles: Record<string, string> = {
  "000032": "House in woodland",
  "000789": "Road construction",
  "000175": "Possible missed change",
  "000381": "Villa near woodland",
  "000389": "House count",
  "000013": "Unchanged landscape",
  "000050": "Small corner structure",
  "000123": "Road and housing",
};
const name = (file: string) => titles[file.match(/\d{6}/)?.[0] || ""] || file;
export default function Workspace() {
  const [meta, set] = useState<MetaResponse>(),
    [d, data] = useState<AnalyzeResponse>(),
    [upload, show] = useState(false),
    [err, error] = useState(""),
    [focus, locate] = useState<number[] | null>(null),
    [req, remember] = useState<RequestPair>({}),
    [pert, change] = useState("clean");
  const seq = useRef(0);
  async function run(p: RequestPair, s = "clean") {
    const id = ++seq.current;
    remember(p);
    change(s);
    show(false);
    error("");
    data(undefined);
    locate(null);
    try {
      const r = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...p, perturbation: s }),
      });
      const json = await r.json();
      if (!r.ok) throw Error(json.detail || json.error || "Analysis failed");
      if (id === seq.current) {
        data(json);
        if (p.random_sample && json.source_file)
          remember({ pair_file: json.source_file });
      }
    } catch (e) {
      if (id === seq.current) error(String(e));
    }
  }
  useEffect(() => {
    let active = true;
    fetch("/api/meta")
      .then((r) => r.json())
      .then((m) => {
        if (active) {
          set(m);
          if (m.showcase.length) run({ pair_file: m.showcase[0].file });
          else error("Upload a pair to begin.");
        }
      })
      .catch(() => error("Unable to connect to TerraWatch."));
    return () => {
      active = false;
    };
  }, []);
  const list = meta?.showcase || [],
    file = req.pair_file || "",
    index = list.findIndex((x) => x.file === file);
  function next(n: number) {
    run(
      { pair_file: list[(index + n + list.length) % list.length].file },
      pert,
    );
  }
  return (
    <div className="shell work">
      <div className="row heading">
        <div>
          <small className="eyebrow">Satellite imagery</small>
          <h1>Change analysis</h1>
        </div>
        <button className="primary" onClick={() => show(true)}>
          <CloudUpload />
          Upload pair
        </button>
      </div>
      <div className="row toolbar">
        <div className="group">
          <div className="select">
            <strong>
              {index >= 0
                ? name(file)
                : req.pair_id || file || "Select example"}
            </strong>
            <ChevronDown />
            <select
              aria-label="Choose example"
              value={index >= 0 ? file : ""}
              onChange={(e) => run({ pair_file: e.target.value }, pert)}
            >
              <option disabled value="">
                Select example
              </option>
              {list.map((x) => (
                <option key={x.file} value={x.file}>
                  {name(x.file)} · {x.file}
                </option>
              ))}
            </select>
          </div>
          <button
            disabled={!list.length}
            title="Previous example"
            onClick={() => next(-1)}
          >
            <ChevronLeft />
          </button>
          <button
            disabled={!list.length}
            title="Next example"
            onClick={() => next(1)}
          >
            <ChevronRight />
          </button>
          <button
            title="Random example"
            onClick={() => run({ random_sample: true }, pert)}
          >
            <Shuffle />
          </button>
        </div>
        <div className="group">
          <small>
            {(d?.mode || meta?.mode || "").replaceAll("_", " ")}{" "}
            {file && " · " + file.replace(".png", "")}
          </small>
          <div className="select">
            <SlidersHorizontal />
            {pert === "clean"
              ? "Original"
              : meta?.perturbations.find((p) => p.id === pert)?.label}
            <ChevronDown />
            <select
              aria-label="Image conditions"
              value={pert}
              disabled={!d}
              onChange={(e) => run(req, e.target.value)}
            >
              {meta?.perturbations.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>
      {err ? (
        <section className="panel pad" role="alert">
          {err}
          <button onClick={() => (meta ? run(req, pert) : location.reload())}>
            Retry
          </button>
        </section>
      ) : !d ? (
        <div role="status" className="loading">
          Comparing images…
        </div>
      ) : (
        <div className="gridwork">
          <div>
            <SpatialViewport data={d} focus={focus} />
            <aside>
              <Info />
              <div>
                Small changes, haze and unfamiliar terrain can reduce accuracy.
                Check the original images.
                {d.operational_advisories
                  .filter((a) => a.severity !== "info")
                  .map((a) => (
                    <p key={a.code}>{a.message}</p>
                  ))}
              </div>
            </aside>
            <details className="panel pad">
              <summary>Processing details</summary>
              <p>
                {d.telemetry.device_name} · {d.mode}
              </p>
              {["Detection", "Caption", "Image inspection", "Verification"].map(
                (x, n) => (
                  <p key={x}>
                    {x} ·{" "}
                    {[
                      d.telemetry.stage_a_ms,
                      d.telemetry.stage_b_ms,
                      d.telemetry.stage_c_ms,
                      d.telemetry.stage_d_ms,
                    ][n]?.toFixed(2)}{" "}
                    ms
                  </p>
                ),
              )}
              <small>
                Model IDs · {d.telemetry.det_sha12} / {d.telemetry.cap_sha12}
              </small>
            </details>
            {d.ground_truth && (
              <details className="panel pad">
                <summary>Compare with reference annotations</summary>
                <div className="pair">
                  <div>
                    <img src={d.images.mask_b64} alt="Prediction" />
                    Prediction
                  </div>
                  <div>
                    <img src={d.ground_truth.mask_b64} alt="Reference" />
                    Reference
                  </div>
                </div>
                {d.ground_truth.reference_captions.map((c, n) => (
                  <p key={n}>{c}</p>
                ))}
                <small>
                  Binary F1 ·{" "}
                  {(100 * d.ground_truth.metrics.binary_f1).toFixed(1)}%
                </small>
              </details>
            )}
          </div>
          <InspectorPanel data={d} onFocus={locate} />
        </div>
      )}
      {upload && (
        <UploadDialog
          close={() => show(false)}
          run={run}
          replay={!!meta?.mode.includes("replay")}
        />
      )}
    </div>
  );
}
