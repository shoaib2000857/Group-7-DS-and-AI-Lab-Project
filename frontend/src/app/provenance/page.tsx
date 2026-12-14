"use client";
import { useEffect, useState } from "react";
import { CHECKPOINT_REGISTRY_SUMMARY as models } from "@/lib/benchmarks";
import type { StatusResponse } from "@/lib/types";
import { Copy, ExternalLink } from "lucide-react";
function CopyText({ value }: { value: string }) {
  const [label, set] = useState("Copy");
  return (
    <button
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          set("Copied");
        } catch {
          set("Select text to copy");
        }
        setTimeout(() => set("Copy"), 2200);
      }}
    >
      <Copy />
      {label}
    </button>
  );
}
export default function System() {
  const [s, set] = useState<StatusResponse>(),
    [fail, error] = useState(false);
  useEffect(() => {
    fetch("/status")
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then(set)
      .catch(() => error(true));
  }, []);
  return (
    <div className="shell work">
      <small className="eyebrow">Runtime and model records</small>
      <div className="row">
        <h1>System details</h1>
        <a className="btn" href="/docs">
          API docs
          <ExternalLink />
        </a>
      </div>
      <div className="dashboard">
        <div>
          <section className="panel pad">
            <h2>Current session</h2>
            {s ? (
              <>
                <p>
                  {s.mode.replaceAll("_", " ")} · {s.hardware.device_name}
                </p>
                <p>
                  {s.sample_count} example pairs · {s.audit_entry_count} review
                  records
                </p>
                {Object.entries(s.checkpoints_present).map(([k, v]) => (
                  <p key={k}>
                    {k} · {v ? "Available" : "Unavailable"}
                  </p>
                ))}
                {s.reason && <p>{s.reason}</p>}
              </>
            ) : fail ? (
              "Status unavailable"
            ) : (
              "Connecting…"
            )}
          </section>
          <section className="panel pad">
            <h2>Run locally</h2>
            {[
              "curl http://127.0.0.1:8000/health",
              `curl http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' -d '{"pair_file":"test_000175.png"}'`,
              "curl http://127.0.0.1:8000/predict -F t1=@before.png -F t2=@after.png",
              "python scripts/download_checkpoints.py --selected-only\npython scripts/reproduce_all.py",
            ].map((x) => (
              <article key={x}>
                <pre>{x}</pre>
                <CopyText value={x} />
              </article>
            ))}
          </section>
        </div>
        <section className="panel pad">
          <h2>Model registry</h2>
          <p>
            Reference files and SHA-256 checksums for the selected models and
            comparisons.
          </p>
          {models.map((m) => (
            <details key={m.name}>
              <summary>{m.name}</summary>
              <p>
                {m.role} · {m.sizeMiB} MiB
              </p>
              <pre>{m.sha256}</pre>
              <CopyText value={m.sha256} />
            </details>
          ))}
        </section>
      </div>
    </div>
  );
}
