"use client";

import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  Cpu,
  Eye,
  FileCheck2,
  Info,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { cn, formatArea, formatMs } from "@/lib/utils";
import type { AnalyzeResponse, MetaResponse, ReviewEntry } from "@/lib/types";

interface InspectorPanelProps {
  data: AnalyzeResponse | null;
  meta: MetaResponse | null;
  reviews: ReviewEntry[];
  onSubmitReview: (payload: {
    reviewer: string;
    human_action: string;
    notes: string;
  }) => Promise<void>;
}

export function InspectorPanel({
  data,
  meta,
  reviews,
  onSubmitReview,
}: InspectorPanelProps) {
  const [revealGt, setRevealGt] = useState(false);
  const [reviewer, setReviewer] = useState("Shoaib (SSSM)");
  const [humanAction, setHumanAction] = useState("confirm_model");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);

  // Reset GT reveal whenever pair changes so blind inference discipline holds
  const pairKey = data?.pair_id || "";
  React.useEffect(() => {
    setRevealGt(false);
  }, [pairKey]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!data) return;
    setSaving(true);
    try {
      await onSubmitReview({ reviewer, human_action: humanAction, notes });
      setNotes("");
    } finally {
      setSaving(false);
    }
  };

  return (
    <aside className="flex w-full lg:w-[416px] xl:w-[440px] shrink-0 flex-col border-t lg:border-t-0 lg:border-l border-white/[0.08] bg-[#090d13] lg:h-[calc(100vh-52px)]">
      <Tabs defaultValue="claims" className="flex flex-1 flex-col min-h-0">
        <TabsList>
          <TabsTrigger value="claims">
            <FileCheck2 className="h-3.5 w-3.5" />
            <span>Claims</span>
            {data && (
              <span className="ml-0.5 rounded bg-white/[0.08] px-1.5 py-0.2 font-mono-tabular text-[10px] text-slate-300">
                {data.claims.length}
              </span>
            )}
          </TabsTrigger>
          <TabsTrigger value="telemetry">
            <Cpu className="h-3.5 w-3.5" />
            <span>Telemetry</span>
          </TabsTrigger>
          <TabsTrigger value="gt">
            <Eye className="h-3.5 w-3.5" />
            <span>Ground Truth</span>
          </TabsTrigger>
          <TabsTrigger value="audit">
            <ClipboardList className="h-3.5 w-3.5" />
            <span>Audit</span>
            {reviews.length > 0 && (
              <span className="ml-0.5 rounded bg-white/[0.08] px-1.5 font-mono-tabular text-[10px] text-slate-300">
                {reviews.length}
              </span>
            )}
          </TabsTrigger>
        </TabsList>

        {/* TAB 1: VERIFICATION CLAIMS */}
        <TabsContent value="claims" className="flex-1 overflow-y-auto p-4 space-y-3.5">
          {!data ? (
            <div className="space-y-3">
              <div className="h-20 rounded-lg border border-white/[0.06] bg-white/[0.02] animate-pulse" />
              <div className="h-44 rounded-lg border border-white/[0.06] bg-white/[0.02] animate-pulse" />
            </div>
          ) : (
            <>
              {/* Operational Advisories (Small Change / Ontology Scope) */}
              {data.operational_advisories?.length > 0 && (
                <div className="space-y-2">
                  {data.operational_advisories.map((adv) => {
                    const isWarn = adv.severity === "warning" || adv.severity === "caution";
                    return (
                      <div
                        key={adv.code}
                        className={cn(
                          "flex items-start gap-2.5 rounded-lg border px-3 py-2.5 text-[11.5px] leading-relaxed",
                          isWarn
                            ? "border-amber-500/25 bg-amber-500/[0.07] text-amber-200/95"
                            : "border-white/[0.08] bg-white/[0.025] text-slate-300"
                        )}
                      >
                        {isWarn ? (
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-400" />
                        ) : (
                          <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-sky-400" />
                        )}
                        <div>
                          <div className="font-medium text-slate-100">{adv.title}</div>
                          <p className="mt-0.5 text-[11px] opacity-85">{adv.message}</p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Stage B Caption & Stage D Verified Output */}
              <div className="rounded-lg border border-white/[0.08] bg-[#0d121b] divide-y divide-white/[0.06]">
                <div className="p-3">
                  <div className="flex items-center justify-between text-[10px] font-mono-tabular uppercase tracking-wider text-slate-400">
                    <span>Stage B · C06 Generated Caption</span>
                    <span className="text-slate-500">388-word vocab</span>
                  </div>
                  <p className="mt-1.5 font-display text-[14px] font-medium text-slate-100 leading-snug">
                    &ldquo;{data.generated_caption}&rdquo;
                  </p>
                </div>
                <div className="p-3 bg-[#0a0f17]">
                  <div className="flex items-center justify-between text-[10px] font-mono-tabular uppercase tracking-wider text-sky-400">
                    <span>Stage D · Verified Output</span>
                    <Badge variant={data.overall_outcome}>{data.overall_outcome}</Badge>
                  </div>
                  <p className="mt-1.5 text-[12.5px] text-slate-200 leading-relaxed">
                    {data.verified_description}
                  </p>
                </div>
              </div>

              {/* Atomic Claim Cards */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between px-0.5">
                  <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                    Atomic Claim Verification ({data.claims.length})
                  </span>
                  <span className="font-mono-tabular text-[10px] text-slate-500">
                    τA=0.60 · τR=0.75 · alarm=50px
                  </span>
                </div>

                {data.claims.map((claim, idx) => {
                  const out = claim.decision.outcome;
                  const probs = claim.decision.probabilities;
                  const pA = Math.round((probs.accept || 0) * 100);
                  const pD = Math.round((probs.defer || 0) * 100);
                  const pR = Math.round((probs.reject || 0) * 100);
                  return (
                    <motion.div
                      key={claim.claim_id}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.16, delay: idx * 0.04 }}
                      className="rounded-lg border border-white/[0.09] bg-[#0c1119] p-3 space-y-2.5"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <span className="font-mono-tabular text-[10px] text-slate-500 uppercase">
                            Claim {idx + 1}
                          </span>
                          <div className="text-[13px] font-medium text-slate-100 leading-snug">
                            &ldquo;{claim.source_span}&rdquo;
                          </div>
                        </div>
                        <Badge variant={out} className="shrink-0">
                          {out}
                        </Badge>
                      </div>

                      {/* Structured Triple & Route */}
                      <div className="flex flex-wrap gap-1.5 font-mono-tabular text-[10px]">
                        <span className="rounded bg-white/[0.04] px-1.5 py-0.5 text-slate-300 border border-white/[0.07]">
                          obj:{claim.object || "scene"}
                        </span>
                        <span className="rounded bg-white/[0.04] px-1.5 py-0.5 text-slate-300 border border-white/[0.07]">
                          act:{claim.action || "none"}
                        </span>
                        {claim.quantity !== null && claim.quantity !== undefined && (
                          <span className="rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-300 border border-amber-500/25">
                            qty:{String(claim.quantity)}
                          </span>
                        )}
                        <span className="rounded bg-sky-400/10 px-1.5 py-0.5 text-sky-300 border border-sky-400/25 truncate max-w-full">
                          {claim.decision.route_reason}
                        </span>
                      </div>

                      {/* Calibrated Probability Distribution Bar */}
                      <div className="space-y-1">
                        <div className="flex justify-between font-mono-tabular text-[10px] text-slate-400">
                          <span className="text-emerald-400">ACCEPT {pA}%</span>
                          <span className="text-amber-400">DEFER {pD}%</span>
                          <span className="text-red-400">REJECT {pR}%</span>
                        </div>
                        <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
                          <div style={{ width: `${pA}%` }} className="bg-emerald-500 transition-all duration-300" />
                          <div style={{ width: `${pD}%` }} className="bg-amber-500 transition-all duration-300" />
                          <div style={{ width: `${pR}%` }} className="bg-red-500 transition-all duration-300" />
                        </div>
                      </div>

                      {/* Stage C Witness Telemetry + Contextual Crops */}
                      <div className="grid grid-cols-[auto_1fr] gap-3 pt-1 border-t border-white/[0.06] items-center">
                        <div className="flex gap-1.5">
                          <div className="flex flex-col items-center gap-0.5">
                            <img
                              src={claim.crop_t1_b64}
                              alt="Witness Crop T1"
                              className="h-14 w-14 rounded border border-white/[0.1] object-cover bg-black"
                            />
                            <span className="font-mono-tabular text-[9px] text-slate-500">CROP T1</span>
                          </div>
                          <div className="flex flex-col items-center gap-0.5">
                            <img
                              src={claim.crop_t2_b64}
                              alt="Witness Crop T2"
                              className="h-14 w-14 rounded border border-white/[0.1] object-cover bg-black"
                            />
                            <span className="font-mono-tabular text-[9px] text-slate-500">CROP T2</span>
                          </div>
                        </div>

                        <div className="grid grid-cols-2 gap-1.5 font-mono-tabular text-[10.5px]">
                          <div className="rounded bg-white/[0.025] px-2 py-1 border border-white/[0.06]">
                            <div className="text-[9px] text-slate-500">PMR</div>
                            <div className="text-slate-200">{claim.witness.pmr.toFixed(2)}</div>
                          </div>
                          <div className="rounded bg-white/[0.025] px-2 py-1 border border-white/[0.06]">
                            <div className="text-[9px] text-slate-500">ΔLAB</div>
                            <div className="text-slate-200">{claim.witness.lab_delta.toFixed(1)}</div>
                          </div>
                          <div className="rounded bg-white/[0.025] px-2 py-1 border border-white/[0.06]">
                            <div className="text-[9px] text-slate-500">RECT.</div>
                            <div className="text-slate-200">{claim.witness.rectilinearity.toFixed(3)}</div>
                          </div>
                          <div className="rounded bg-white/[0.025] px-2 py-1 border border-white/[0.06]">
                            <div className="text-[9px] text-slate-500">CLASS PX</div>
                            <div className="text-slate-200">{claim.mask_summary.class_change_pixels ?? 0}</div>
                          </div>
                        </div>
                      </div>
                    </motion.div>
                  );
                })}
              </div>
            </>
          )}
        </TabsContent>

        {/* TAB 2: PIPELINE TELEMETRY & HARDWARE */}
        <TabsContent value="telemetry" className="flex-1 overflow-y-auto p-4 space-y-4">
          {data && (
            <>
              <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3.5 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                    Stage Latency Waterfall
                  </span>
                  <span className="font-mono-tabular text-xs font-semibold text-sky-300">
                    {formatMs(data.telemetry.total_ms)}
                  </span>
                </div>
                {[
                  { label: "Stage A · D03 BIT-ResNet18", ms: data.telemetry.stage_a_ms, color: "bg-sky-400" },
                  { label: "Stage B · C06 RSCaMa", ms: data.telemetry.stage_b_ms, color: "bg-indigo-400" },
                  { label: "Stage C · OpenCV Witness", ms: data.telemetry.stage_c_ms, color: "bg-emerald-400" },
                  { label: "Stage D · Hybrid Gate", ms: data.telemetry.stage_d_ms, color: "bg-amber-400" },
                ].map((st) => {
                  const pct = Math.max(3, Math.min(100, (st.ms / Math.max(data.telemetry.total_ms, 0.1)) * 100));
                  return (
                    <div key={st.label} className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-300">{st.label}</span>
                        <span className="font-mono-tabular text-slate-200">{formatMs(st.ms)}</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-white/[0.07] overflow-hidden">
                        <div style={{ width: `${pct}%` }} className={cn("h-full rounded-full", st.color)} />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3.5 space-y-2.5">
                <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                  Spatial Footprint Breakdown
                </span>
                <div className="grid grid-cols-2 gap-2 font-mono-tabular text-xs">
                  <div className="rounded border border-white/[0.07] bg-white/[0.02] p-2.5">
                    <div className="text-[10px] text-slate-500">BUILDING CHANGE</div>
                    <div className="mt-0.5 text-sm font-semibold text-red-300">{data.telemetry.bldg_px} px</div>
                    <div className="text-[10px] text-slate-500">{formatArea(data.telemetry.bldg_px, data.telemetry.gsd_m)}</div>
                  </div>
                  <div className="rounded border border-white/[0.07] bg-white/[0.02] p-2.5">
                    <div className="text-[10px] text-slate-500">ROAD CHANGE</div>
                    <div className="mt-0.5 text-sm font-semibold text-sky-300">{data.telemetry.road_px} px</div>
                    <div className="text-[10px] text-slate-500">{formatArea(data.telemetry.road_px, data.telemetry.gsd_m)}</div>
                  </div>
                </div>
              </div>
            </>
          )}

          {meta && (
            <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3.5 space-y-2 text-[11.5px]">
              <div className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                Detected Runtime Hardware
              </div>
              <dl className="grid grid-cols-2 gap-y-1.5 font-mono-tabular text-[11px]">
                <dt className="text-slate-500">Backend</dt>
                <dd className="text-slate-200 text-right uppercase">{meta.hardware.selected_backend}</dd>
                <dt className="text-slate-500">Device</dt>
                <dd className="text-slate-200 text-right truncate" title={meta.hardware.device_name}>
                  {meta.hardware.device_name}
                </dd>
                <dt className="text-slate-500">Scan Kernel</dt>
                <dd className="text-sky-300 text-right">{meta.kernel_mode}</dd>
                <dt className="text-slate-500">Mode</dt>
                <dd className="text-slate-200 text-right">{meta.mode}</dd>
                <dt className="text-slate-500">D03 SHA-256</dt>
                <dd className="text-emerald-300 text-right">{meta.det_sha12}</dd>
                <dt className="text-slate-500">C06 SHA-256</dt>
                <dd className="text-emerald-300 text-right">{meta.cap_sha12}</dd>
              </dl>
            </div>
          )}
        </TabsContent>

        {/* TAB 3: POST-PREDICTION GROUND TRUTH */}
        <TabsContent value="gt" className="flex-1 overflow-y-auto p-4 space-y-4">
          <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3.5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-xs font-medium text-slate-100">
                  Post-Prediction Ground Truth Reveal
                </div>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  Hidden by default to preserve blind evaluation discipline.
                </p>
              </div>
              <Switch
                checked={revealGt}
                disabled={!data?.ground_truth}
                onCheckedChange={setRevealGt}
                aria-label="Reveal Ground Truth"
              />
            </div>
          </div>

          {!data?.ground_truth ? (
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-5 text-center text-xs text-slate-400">
              Ground truth masks and human reference captions are unavailable for custom uploaded imagery.
            </div>
          ) : !revealGt ? (
            <div className="rounded-lg border border-dashed border-white/[0.12] bg-white/[0.015] p-6 text-center space-y-2">
              <ShieldAlert className="h-5 w-5 text-slate-500 mx-auto" />
              <div className="text-xs font-medium text-slate-300">Ground Truth Masked</div>
              <p className="text-[11px] text-slate-500">
                Toggle the switch above after inspecting model predictions to compare against the official LEVIR-MCI mask and human captions.
              </p>
            </div>
          ) : (
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-3.5"
            >
              <div className="grid grid-cols-2 gap-2.5">
                <div className="overflow-hidden rounded-lg border border-white/[0.1] bg-black">
                  <div className="border-b border-white/[0.07] bg-[#0d131c] px-2 py-1 font-mono-tabular text-[9.5px] text-slate-400">
                    OFFICIAL GT MASK
                  </div>
                  <img src={data.ground_truth.mask_b64} alt="GT Mask" className="w-full aspect-square object-cover" />
                </div>
                <div className="overflow-hidden rounded-lg border border-white/[0.1] bg-black">
                  <div className="border-b border-white/[0.07] bg-[#0d131c] px-2 py-1 font-mono-tabular text-[9.5px] text-slate-400">
                    T2 + GT OVERLAY
                  </div>
                  <img src={data.ground_truth.overlay_b64} alt="GT Overlay" className="w-full aspect-square object-cover" />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 font-mono-tabular">
                <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-2.5">
                  <div className="text-[10px] text-slate-500">CHANGE mIoU</div>
                  <div className="text-base font-semibold text-sky-300">
                    {data.ground_truth.metrics.change_miou.toFixed(2)}%
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-2.5">
                  <div className="text-[10px] text-slate-500">BINARY F1</div>
                  <div className="text-base font-semibold text-emerald-300">
                    {data.ground_truth.metrics.binary_f1.toFixed(2)}%
                  </div>
                </div>
              </div>

              {data.ground_truth.reference_captions.length > 0 && (
                <div className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3 space-y-1.5">
                  <div className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
                    Human Reference Captions ({data.ground_truth.reference_captions.length})
                  </div>
                  <ul className="space-y-1.5 text-[11.5px] text-slate-300">
                    {data.ground_truth.reference_captions.map((rc, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="font-mono-tabular text-slate-500">{i + 1}.</span>
                        <span>{rc}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </motion.div>
          )}
        </TabsContent>

        {/* TAB 4: HUMAN-IN-THE-LOOP ANALYST AUDIT LOG */}
        <TabsContent value="audit" className="flex-1 overflow-y-auto p-4 space-y-4">
          <form
            onSubmit={handleSave}
            className="rounded-lg border border-white/[0.08] bg-[#0c1119] p-3.5 space-y-3"
          >
            <div className="flex items-center justify-between">
              <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                Record Analyst Sign-Off
              </span>
              <span className="font-mono-tabular text-[10px] text-slate-500">Append-Only SQLite</span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1">
                <label className="text-[10px] font-mono-tabular text-slate-500 uppercase">Reviewer</label>
                <input
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  required
                  className="h-8 w-full rounded-md border border-white/[0.1] bg-[#070a0f] px-2.5 text-xs text-slate-100 focus:border-sky-400/60 focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[10px] font-mono-tabular text-slate-500 uppercase">Disposition</label>
                <select
                  value={humanAction}
                  onChange={(e) => setHumanAction(e.target.value)}
                  className="h-8 w-full rounded-md border border-white/[0.1] bg-[#070a0f] px-2 text-xs text-slate-100 focus:border-sky-400/60 focus:outline-none"
                >
                  <option value="confirm_model">Confirm Model</option>
                  <option value="override_accept">Override → Accept</option>
                  <option value="override_reject">Override → Reject</option>
                  <option value="flag_review">Flag Escalation</option>
                </select>
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[10px] font-mono-tabular text-slate-500 uppercase">Analyst Notes</label>
              <input
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Optional provenance or verification note..."
                className="h-8 w-full rounded-md border border-white/[0.1] bg-[#070a0f] px-2.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-400/60 focus:outline-none"
              />
            </div>

            <Button type="submit" variant="primary" className="w-full" disabled={saving || !data}>
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>{saving ? "Recording Entry..." : "Commit Immutable Audit Record"}</span>
            </Button>
          </form>

          <div className="space-y-2">
            <div className="flex items-center justify-between px-0.5">
              <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
                Audit Trail ({reviews.length})
              </span>
              <Sparkles className="h-3 w-3 text-slate-600" />
            </div>

            {reviews.length === 0 ? (
              <div className="rounded-lg border border-white/[0.06] bg-white/[0.015] p-4 text-center text-xs text-slate-500">
                No analyst overrides logged yet.
              </div>
            ) : (
              <div className="space-y-2">
                {reviews.map((ev) => (
                  <div
                    key={ev.id}
                    className="rounded-lg border border-white/[0.07] bg-[#0c1119] p-2.5 text-[11px] space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-slate-200">{ev.reviewer}</span>
                      <span className="font-mono-tabular text-[10px] text-slate-500">{ev.ts}</span>
                    </div>
                    <div className="font-mono-tabular text-[10.5px] text-slate-400">
                      <span className="text-slate-300">{ev.pair_id}</span> · model:{ev.model_verdict} →{" "}
                      <span className="text-sky-300">{ev.human_action}</span>
                    </div>
                    {ev.notes && <p className="text-slate-400 text-[11px]">{ev.notes}</p>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </TabsContent>
      </Tabs>
    </aside>
  );
}
