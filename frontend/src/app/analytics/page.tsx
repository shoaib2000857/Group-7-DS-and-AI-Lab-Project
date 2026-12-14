"use client";
import { useState } from "react";
import {
  DETECTOR_TEST_METRICS as detectors,
  VERIFIER_POLICY_METRICS as policies,
  STRESS_TEST_METRICS as stress,
  AREA_STRATA_METRICS as size,
  COMPUTE_LATENCY_METRICS as speed,
} from "@/lib/benchmarks";
function Chart({
  title,
  description,
  rows,
  unit = "%",
}: {
  title: string;
  description: string;
  rows: [string, number][];
  unit?: string;
}) {
  return (
    <section className="panel pad">
      <h2>{title}</h2>
      <p>{description}</p>
      {rows.map(([k, v]) => (
        <div className="metric" key={k}>
          <span>{k}</span>
          <div>
            <i
              style={{
                width: (v / Math.max(...rows.map((r) => r[1]))) * 100 + "%",
              }}
            />
          </div>
          <strong>
            {v}
            {unit}
          </strong>
        </div>
      ))}
    </section>
  );
}
export default function Performance() {
  const [f1, set] = useState(false);
  return (
    <div className="shell work">
      <small className="eyebrow">Benchmark results</small>
      <h1>System performance</h1>
      <p>
        Results across 1,858 held-out LEVIR-MCI image pairs. Each chart uses its
        own scale.
      </p>
      <div className="dashboard">
        <div>
          <div className="seg">
            <button aria-pressed={!f1} onClick={() => set(false)}>
              Class overlap
            </button>
            <button aria-pressed={f1} onClick={() => set(true)}>
              Binary F1
            </button>
          </div>
          <Chart
            title="Change detection"
            description={
              f1
                ? "F1 balances detection precision and recall across all changed pixels."
                : "Mean overlap between predicted and labelled road and building changes. D03 is the deployed detector."
            }
            rows={detectors.map((x) => [x.model, f1 ? x.f1 : x.miou])}
          />
          <Chart
            title="Change size"
            description="Small changes are easier to miss. Binary F1 by annotated area, with overlapping size groups."
            rows={size.map((x) => [
              x.pxRange + " · " + x.pairs + " pairs",
              x.f1,
            ])}
          />
          <Chart
            title="Finding verification"
            description="Precision against proxy labels for 185 claims. Human reviewers separately agreed on 62 supported acceptances out of 62 consensus cases."
            rows={policies.map((x) => [x.policy, x.precision])}
          />
        </div>
        <div>
          <Chart
            title="Hardware comparison"
            description="Time per stage. D03 detects changes, C06 writes captions and Qwen inspects escalations. Compare the same stage across devices. Lower is faster."
            rows={speed.map((x) => [x.stage, x.ms])}
            unit=" ms"
          />
          <section className="panel pad">
            <h3>What this means in practice</h3>
            <p>
              On Apple M4, GPU detection took 20.52 ms versus 43.87 ms on CPU. A
              warm Cloud Run upload took 1.09 seconds end to end on four virtual
              CPUs. Sample replay skips neural inference.
            </p>
          </section>
          <Chart
            title="Image quality"
            description="D03 change-class overlap under selected conditions. Check hazy or misaligned scenes manually."
            rows={stress.map((x) => [x.condition, x.d03])}
          />
        </div>
      </div>
    </div>
  );
}
