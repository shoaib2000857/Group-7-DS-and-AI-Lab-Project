"use client";

import React from "react";
import { motion } from "framer-motion";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  Legend,
} from "recharts";
import {
  Activity,
  Cpu,
  ShieldCheck,
  Target,
  Zap,
  AlertCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  AREA_STRATA_METRICS,
  COMPUTE_LATENCY_METRICS,
  DETECTOR_TEST_METRICS,
  STRESS_TEST_METRICS,
  VERIFIER_POLICY_METRICS,
} from "@/lib/benchmarks";

const TOOLTIP_STYLE = {
  backgroundColor: "#0a0e14",
  border: "1px solid rgba(255,255,255,0.12)",
  borderRadius: "8px",
  fontSize: "11.5px",
  fontFamily: "var(--font-mono)",
  color: "#f1f5f9",
};

export default function AnalyticsPage() {
  return (
    <div className="mx-auto w-full max-w-[1400px] px-6 py-7 space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/[0.08] pb-5">
        <div>
          <div className="font-mono-tabular text-[10.5px] uppercase tracking-[0.14em] text-sky-400">
            Milestone 5 · Locked Single-Pass Evaluation
          </div>
          <h1 className="mt-1 font-display text-2xl font-semibold tracking-tight text-slate-100">
            Held-Out Test Benchmark Analytics
          </h1>
          <p className="mt-1 text-xs text-slate-400 max-w-2xl leading-relaxed">
            Verified performance across 1,858 LEVIR-MCI Test pairs (121.77M pixels, 9,290 human captions), 17 perturbation conditions, 1,672 SECOND-CC transfer pairs, 185 blind verification claims, 240 dual-rater human annotations, and 4 hardware backends.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="sky">ZERO RETRAINING</Badge>
          <Badge variant="accept">SHA-256 PINNED</Badge>
        </div>
      </div>

      {/* Executive KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        {[
          {
            label: "Stage A · D03 Change mIoU",
            value: "75.93%",
            sub: "86.83% Bin F1 · 0.9901 ROC · 0.9361 PR",
            icon: Target,
            accent: "text-sky-400",
          },
          {
            label: "Stage B · C06 Captioner",
            value: "0.6126",
            sub: "BLEU-4 · 0.9490 BERTScore · 3.57% NC FA",
            icon: Activity,
            accent: "text-indigo-400",
          },
          {
            label: "Stage D · Hybrid Verifier",
            value: "93.94%",
            sub: "Proxy Precision · 90.27% VLM Savings · 0.071 ECE",
            icon: ShieldCheck,
            accent: "text-emerald-400",
          },
          {
            label: "Blind Human Audit (240 Ratings)",
            value: "62 / 62",
            sub: "100% Consensus · 62/67 (92.54%) Worst-Case",
            icon: Zap,
            accent: "text-amber-400",
          },
        ].map((card, i) => {
          const Icon = card.icon;
          return (
            <motion.div
              key={card.label}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2, delay: i * 0.04 }}
              className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-4 space-y-2"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
                  {card.label}
                </span>
                <Icon className={`h-4 w-4 ${card.accent}`} />
              </div>
              <div className="font-display text-2xl font-semibold tracking-tight text-slate-100 font-mono-tabular">
                {card.value}
              </div>
              <div className="font-mono-tabular text-[10.5px] text-slate-500">
                {card.sub}
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Row 1: Detector Architectures & Verifier Pareto */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-100">
                Detector Architecture Comparison (1,858 Test Pairs)
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Change-Class mIoU (%) vs. Binary Change F1 (%) across all 5 frozen neural models.
              </p>
            </div>
            <Badge variant="neutral">LEVIR-MCI TEST</Badge>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={DETECTOR_TEST_METRICS} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis domain={[65, 92]} tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Legend wrapperStyle={{ fontSize: "11px", paddingTop: "8px" }} />
                <Bar dataKey="miou" name="Change mIoU (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="Binary F1 (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-100">
                Claim Verification Policies: Precision vs. VLM Calls
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Val-locked Mask-First Hybrid leads precision (93.94%) while cutting Qwen3-VL calls by 90.27%.
              </p>
            </div>
            <Badge variant="accept">185 BLIND CLAIMS</Badge>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={VERIFIER_POLICY_METRICS} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis dataKey="policy" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 105]} tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Legend wrapperStyle={{ fontSize: "11px", paddingTop: "8px" }} />
                <Bar dataKey="precision" name="Proxy Precision (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="vlmRate" name="VLM Call Rate (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: 17-Condition Stress Suite & Area Stratification */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-100">
                Held-Out Stress Suite: D03 vs. A03 (mIoU %)
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                D03 wins 12/17 conditions (+33.63 pts blur r=2.0, +12.03 pts 0.5x downscale); A03 leads cloud haze.
              </p>
            </div>
            <Badge variant="sky">12 / 17 WINS</Badge>
          </div>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={STRESS_TEST_METRICS}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 26, bottom: 0 }}
              >
                <CartesianGrid stroke="rgba(255,255,255,0.06)" horizontal={false} />
                <XAxis type="number" domain={[0, 85]} tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis type="category" dataKey="condition" width={88} tick={{ fill: "#cbd5e1", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="d03" name="D03 BIT-R18" fill="#38bdf8" radius={[0, 3, 3, 0]} barSize={9} />
                <Bar dataKey="a03" name="A03 Siam-UNet" fill="#64748b" radius={[0, 3, 3, 0]} barSize={9} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5 flex flex-col justify-between">
          <div>
            <div className="mb-4 flex items-start justify-between gap-2">
              <div>
                <h2 className="font-display text-sm font-semibold text-slate-100">
                  Change-Area Stratification &amp; Practical Footprint Envelope
                </h2>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  D03 Binary F1 (%) stratified by ground-truth physical area at 0.5 m GSD.
                </p>
              </div>
              <Badge variant="defer">SCALE BOUNDARY</Badge>
            </div>
            <div className="h-[225px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={AREA_STRATA_METRICS} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                  <XAxis dataKey="pxRange" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                  <Bar dataKey="f1" name="D03 Binary F1 (%)" radius={[4, 4, 0, 0]}>
                    {AREA_STRATA_METRICS.map((entry, idx) => (
                      <Cell
                        key={entry.stratum}
                        fill={idx === 0 ? "#ef4444" : idx <= 1 ? "#f59e0b" : "#38bdf8"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="mt-3 flex items-start gap-2.5 rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2 text-[11px] text-amber-200/90">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-amber-400" />
            <span>
              <strong>Operational Guidance:</strong> TerraWatch is validated for 0.5 m RGB road and building monitoring (87.68% F1 on &gt;1,000 m² projects). Edits under 164 m² (48.88% F1) and tiny &lt;62.5 m² structures (12.99% F1) carry elevated miss risk.
            </span>
          </div>
        </div>
      </div>

      {/* Row 3: Cross-Platform Compute Latency */}
      <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-100 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-sky-400" />
              <span>Cross-Platform Stage Inference Latency (Batch-1 P50 ms)</span>
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Measured across RTX 4060 CUDA, Colab Tesla T4 CUDA, Apple M4 MPS, and Apple M4 CPU. Exact Triton fused scan cuts C06 latency 3.83× (89.35 ms → 23.30 ms).
            </p>
          </div>
          <Badge variant="sky">3.83× TRITON SPEEDUP</Badge>
        </div>
        <div className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={COMPUTE_LATENCY_METRICS} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
              <XAxis dataKey="stage" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="ms" name="P50 Latency (ms)" radius={[4, 4, 0, 0]}>
                {COMPUTE_LATENCY_METRICS.map((entry) => (
                  <Cell
                    key={entry.stage}
                    fill={
                      entry.stage.includes("Triton")
                        ? "#10b981"
                        : entry.stage.includes("Qwen")
                          ? "#f59e0b"
                          : "#38bdf8"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
