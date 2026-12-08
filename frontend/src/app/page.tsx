"use client";

import React, { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Shuffle,
  Upload,
  SlidersHorizontal,
  Radar,
  RefreshCw,
} from "lucide-react";
import { SpatialViewport } from "@/components/spatial-viewport";
import { InspectorPanel } from "@/components/inspector-panel";
import { UploadDialog } from "@/components/upload-dialog";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { AnalyzeResponse, MetaResponse, ReviewEntry } from "@/lib/types";

interface ActiveRequest {
  pair_file?: string;
  random_sample?: boolean;
  t1_b64?: string;
  t2_b64?: string;
  pair_id?: string;
  caption?: string;
}

function outcomeDotColor(hint?: string): string {
  if (!hint) return "bg-slate-500";
  const h = hint.toLowerCase();
  if (h.includes("reject") || h.includes("hallucination")) return "bg-red-400";
  if (h.includes("defer") || h.includes("count") || h.includes("ontology")) return "bg-amber-400";
  return "bg-emerald-400";
}

export default function WorkbenchPage() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [data, setData] = useState<AnalyzeResponse | null>(null);
  const [reviews, setReviews] = useState<ReviewEntry[]>([]);
  const [selectedFile, setSelectedFile] = useState<string>("test_000032.png");
  const [perturbation, setPerturbation] = useState<string>("clean");
  const [lastReq, setLastReq] = useState<ActiveRequest>({ pair_file: "test_000032.png" });
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const loadReviews = useCallback(async () => {
    try {
      const r = await fetch("/api/reviews");
      if (r.ok) setReviews(await r.json());
    } catch {
      // ignore transient errors
    }
  }, []);

  const runAnalyze = useCallback(
    async (req: ActiveRequest, pert: string) => {
      setLoading(true);
      setError(null);
      try {
        const resp = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...req, perturbation: pert }),
        });
        const json = await resp.json();
        if (!resp.ok) {
          throw new Error(json.detail || json.error || "Inference request failed");
        }
        setData(json);
        if (json.source_file) {
          setSelectedFile(json.source_file);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    let alive = true;
    fetch("/api/meta")
      .then((r) => r.json())
      .then((m: MetaResponse) => {
        if (!alive) return;
        setMeta(m);
        const first = m.showcase?.[0]?.file || "test_000032.png";
        setSelectedFile(first);
        setLastReq({ pair_file: first });
        runAnalyze({ pair_file: first }, "clean");
      })
      .catch((e) => {
        if (alive) setError(`Failed to connect to TerraWatch API: ${e.message}`);
      });
    loadReviews();
    return () => {
      alive = false;
    };
  }, [runAnalyze, loadReviews]);

  const handleSelectPreset = (file: string) => {
    const req: ActiveRequest = { pair_file: file };
    setSelectedFile(file);
    setLastReq(req);
    runAnalyze(req, perturbation);
  };

  const handleRandom = () => {
    const req: ActiveRequest = { random_sample: true };
    setSelectedFile("");
    setLastReq(req);
    runAnalyze(req, perturbation);
  };

  const handlePerturbationChange = (nextPert: string) => {
    setPerturbation(nextPert);
    const req =
      lastReq.random_sample && data?.source_file
        ? { pair_file: data.source_file }
        : lastReq;
    setLastReq(req);
    runAnalyze(req, nextPert);
  };

  const handleCustomAnalyze = async (payload: {
    t1_b64: string;
    t2_b64: string;
    pair_id: string;
    caption?: string;
  }) => {
    setSelectedFile("");
    setLastReq(payload);
    await runAnalyze(payload, perturbation);
  };

  const handleSubmitReview = async (payload: {
    reviewer: string;
    human_action: string;
    notes: string;
  }) => {
    if (!data) return;
    await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pair_id: data.pair_id,
        model_verdict: data.overall_outcome,
        mode: data.mode,
        perturbation: data.perturbation,
        ...payload,
      }),
    });
    await loadReviews();
  };

  return (
    <div className="flex flex-1 flex-col lg:flex-row min-h-0 lg:h-[calc(100vh-52px)]">
      {/* LEFT MISSION RAIL */}
      <aside className="flex w-full lg:w-[272px] shrink-0 flex-col border-b lg:border-b-0 lg:border-r border-white/[0.08] bg-[#080c11]">
        {/* Rail Header */}
        <div className="flex items-center justify-between border-b border-white/[0.08] px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-400">
            <Radar className="h-3.5 w-3.5 text-sky-400" />
            <span>Held-Out Test Queue</span>
          </div>
          <span className="font-mono-tabular text-[10px] text-slate-500">
            {meta?.showcase?.length || 8} CASES
          </span>
        </div>

        {/* Showcase List */}
        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {(meta?.showcase || []).map((item) => {
            const active = selectedFile === item.file;
            return (
              <button
                key={item.file}
                type="button"
                onClick={() => handleSelectPreset(item.file)}
                className={cn(
                  "relative w-full rounded-md px-2.5 py-2 text-left transition-colors cursor-pointer group",
                  active
                    ? "bg-white/[0.07] text-slate-100"
                    : "text-slate-400 hover:bg-white/[0.035] hover:text-slate-200"
                )}
              >
                {active && (
                  <motion.span
                    layoutId="case-active-bar"
                    className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-full bg-sky-400"
                  />
                )}
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono-tabular text-[11.5px] font-medium truncate">
                    {item.file.replace(".png", "")}
                  </span>
                  <span className="inline-flex items-center gap-1.5 shrink-0 font-mono-tabular text-[9.5px] uppercase text-slate-400">
                    <span className={cn("h-1.5 w-1.5 rounded-full", outcomeDotColor(item.outcome_hint || item.tag))} />
                    {item.tag}
                  </span>
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500 truncate group-hover:text-slate-400">
                  {item.title}
                </div>
              </button>
            );
          })}
        </div>

        {/* Pinned Bottom Controls */}
        <div className="border-t border-white/[0.08] bg-[#06090e] p-3 space-y-2.5">
          <div className="space-y-1">
            <label className="flex items-center gap-1.5 font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
              <SlidersHorizontal className="h-3 w-3 text-slate-500" />
              <span>Stress Perturbation</span>
            </label>
            <select
              value={perturbation}
              onChange={(e) => handlePerturbationChange(e.target.value)}
              className="h-8 w-full rounded-md border border-white/[0.1] bg-[#0b1017] px-2 text-xs text-slate-200 focus:border-sky-400/60 focus:outline-none cursor-pointer"
            >
              {(meta?.perturbations || [{ id: "clean", label: "Clean (Reference)" }]).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <Button variant="secondary" size="sm" onClick={handleRandom} disabled={loading}>
              <Shuffle className="h-3 w-3 text-sky-400" />
              <span>Random</span>
            </Button>
            <Button variant="primary" size="sm" onClick={() => setUploadOpen(true)}>
              <Upload className="h-3 w-3" />
              <span>Upload Pair</span>
            </Button>
          </div>

          {error && (
            <div className="rounded-md border border-red-500/30 bg-red-500/10 px-2.5 py-2 text-[11px] text-red-300 flex items-center justify-between gap-2">
              <span className="truncate">{error}</span>
              <button
                type="button"
                onClick={() => runAnalyze(lastReq, perturbation)}
                className="shrink-0 text-red-200 hover:text-white cursor-pointer"
              >
                <RefreshCw className="h-3 w-3" />
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* CENTER SPATIAL VIEWPORT */}
      <SpatialViewport data={data} loading={loading} />

      {/* RIGHT TABBED ANALYSIS INSPECTOR */}
      <InspectorPanel
        data={data}
        meta={meta}
        reviews={reviews}
        onSubmitReview={handleSubmitReview}
      />

      {/* CUSTOM UPLOAD MODAL */}
      <UploadDialog
        open={uploadOpen}
        onOpenChange={setUploadOpen}
        onAnalyzeCustom={handleCustomAnalyze}
      />
    </div>
  );
}
