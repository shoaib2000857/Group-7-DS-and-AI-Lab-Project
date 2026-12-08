"use client";

import React, { useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Columns2,
  Grid2x2,
  ZoomIn,
  Eye,
  EyeOff,
  Crosshair,
  Clock,
  Layers,
} from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { cn, formatArea, formatMs } from "@/lib/utils";
import type { AnalyzeResponse } from "@/lib/types";

type ViewMode = "compare" | "quad" | "zoom";

interface SpatialViewportProps {
  data: AnalyzeResponse | null;
  loading: boolean;
}

export function SpatialViewport({ data, loading }: SpatialViewportProps) {
  const [viewMode, setViewMode] = useState<ViewMode>("compare");
  const [wipePct, setWipePct] = useState<number>(24);
  const [maskOpacity, setMaskOpacity] = useState<number>(78);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [zoomScale, setZoomScale] = useState<number>(2);
  const [dragging, setDragging] = useState<boolean>(false);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const updatePointerWipe = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setWipePct(Math.max(2, Math.min(98, pct)));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    setDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    updatePointerWipe(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updatePointerWipe(e.clientX);
  };

  const handlePointerUp = () => {
    setDragging(false);
  };

  const outcome = data?.overall_outcome || "defer";
  const effectiveOpacity = showOverlay ? maskOpacity / 100 : 0;
  const hasRgbaOverlay = Boolean(data?.images?.overlay_rgba_b64);

  return (
    <section className="relative flex flex-1 flex-col min-w-0 telemetry-grid overflow-hidden">
      {/* Top Floating Telemetry Ribbon */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#070b10]/90 px-4 py-2.5 backdrop-blur-sm">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-1.5 text-[11px] font-mono-tabular text-slate-400">
            <Crosshair className="h-3.5 w-3.5 text-sky-400 shrink-0" />
            <span className="truncate font-medium text-slate-100">
              {data ? data.pair_id : "INITIALIZING STREAM"}
            </span>
          </div>
          {data && data.perturbation !== "clean" && (
            <Badge variant="defer">STRESS · {data.perturbation}</Badge>
          )}
        </div>

        <div className="flex items-center gap-4 text-[11px] font-mono-tabular">
          {data && (
            <>
              <div className="hidden sm:flex items-center gap-1.5 text-slate-400">
                <Layers className="h-3.5 w-3.5 text-slate-500" />
                <span>CHANGE</span>
                <span className="text-slate-100 font-medium">
                  {data.telemetry.changed_pct.toFixed(2)}%
                </span>
                <span className="text-slate-500">
                  ({formatArea(data.telemetry.changed_px, data.telemetry.gsd_m)})
                </span>
              </div>
              <div className="hidden md:flex items-center gap-1.5 text-slate-400">
                <Clock className="h-3.5 w-3.5 text-slate-500" />
                <span className="text-slate-100 font-medium">
                  {formatMs(data.telemetry.total_ms)}
                </span>
              </div>
              <Badge variant={outcome}>{outcome}</Badge>
            </>
          )}
        </div>
      </div>

      {/* Main Spatial Canvas */}
      <div className="relative flex flex-1 items-center justify-center p-5 overflow-auto">
        {loading && (
          <div className="pointer-events-none absolute inset-x-0 top-0 h-[2px] overflow-hidden bg-sky-400/10">
            <div className="h-full w-1/2 bg-gradient-to-r from-transparent via-sky-400 to-transparent animate-orbital-sweep" />
          </div>
        )}

        <AnimatePresence mode="wait">
          {!data ? (
            <motion.div
              key="skeleton"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex flex-col items-center gap-3 text-slate-500"
            >
              <div className="h-64 w-64 rounded-lg border border-white/[0.08] bg-white/[0.02] animate-pulse" />
              <span className="font-mono-tabular text-[11px] tracking-widest uppercase">
                Acquiring bitemporal tile...
              </span>
            </motion.div>
          ) : viewMode === "compare" ? (
            <motion.div
              key="compare"
              initial={{ opacity: 0, scale: 0.99 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.99 }}
              transition={{ duration: 0.18 }}
              className="flex flex-col items-center gap-3 w-full max-w-[520px]"
            >
              <div
                ref={stageRef}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
                className="relative w-full aspect-square max-h-[calc(100vh-245px)] rounded-lg overflow-hidden border border-white/[0.14] bg-black shadow-2xl shadow-black/70 select-none cursor-ew-resize"
              >
                {/* Base Layer: T1 (Before) */}
                <img
                  src={data.images.t1_b64}
                  alt="T1 Before satellite pass"
                  draggable={false}
                  className="absolute inset-0 h-full w-full object-cover"
                />

                {/* Clipped Right Layer: T2 (After) + Live Opacity Overlay */}
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 0 0 ${wipePct}%)` }}
                >
                  <img
                    src={data.images.t2_b64}
                    alt="T2 After satellite pass"
                    draggable={false}
                    className="absolute inset-0 h-full w-full object-cover"
                  />
                  {effectiveOpacity > 0 && (
                    <img
                      src={hasRgbaOverlay ? data.images.overlay_rgba_b64! : data.images.overlay_b64}
                      alt="D03 semantic change overlay"
                      draggable={false}
                      style={{ opacity: effectiveOpacity }}
                      className="absolute inset-0 h-full w-full object-cover transition-opacity duration-150"
                    />
                  )}
                </div>

                {/* Active inference scanline */}
                {loading && (
                  <div className="pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-sky-400/0 via-sky-400/20 to-sky-400/0 animate-scan-down" />
                )}

                {/* Precision Corner Reticles */}
                <span className="pointer-events-none absolute left-2 top-2 h-3 w-3 border-l border-t border-white/40" />
                <span className="pointer-events-none absolute right-2 top-2 h-3 w-3 border-r border-t border-white/40" />
                <span className="pointer-events-none absolute left-2 bottom-2 h-3 w-3 border-l border-b border-white/40" />
                <span className="pointer-events-none absolute right-2 bottom-2 h-3 w-3 border-r border-b border-white/40" />

                {/* Split Line & Handle */}
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-sky-300/90 shadow-[0_0_12px_rgba(56,189,248,0.8)]"
                  style={{ left: `${wipePct}%` }}
                >
                  <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 flex h-7 w-7 items-center justify-center rounded-full border border-sky-300/80 bg-[#05070a]/90 text-sky-300 shadow-lg">
                    <Columns2 className="h-3.5 w-3.5" />
                  </div>
                </div>

                {/* Floating Corner Labels */}
                <div className="pointer-events-none absolute left-3 top-3 rounded bg-[#05070a]/80 px-2 py-0.5 font-mono-tabular text-[10px] uppercase tracking-wider text-slate-200 border border-white/[0.12] backdrop-blur-sm">
                  T1 · BEFORE
                </div>
                <div className="pointer-events-none absolute right-3 top-3 rounded bg-[#05070a]/80 px-2 py-0.5 font-mono-tabular text-[10px] uppercase tracking-wider text-sky-300 border border-sky-400/30 backdrop-blur-sm">
                  T2 · AFTER {showOverlay ? `+ MASK (${maskOpacity}%)` : ""}
                </div>
                <div className="pointer-events-none absolute left-3 bottom-3 rounded bg-[#05070a]/80 px-2 py-0.5 font-mono-tabular text-[10px] text-slate-400 border border-white/[0.08]">
                  256×256 · 0.5 m/px · 128×128 m
                </div>
              </div>
            </motion.div>
          ) : viewMode === "quad" ? (
            <motion.div
              key="quad"
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18 }}
              className="grid grid-cols-2 gap-3 w-full max-w-[560px]"
            >
              {[
                { label: "01 · T1 BEFORE", src: data.images.t1_b64, accent: "text-slate-300" },
                { label: "02 · T2 AFTER", src: data.images.t2_b64, accent: "text-slate-300" },
                { label: "03 · D03 OVERLAY + BBOX", src: data.images.overlay_b64, accent: "text-sky-300" },
                { label: "04 · 3-CLASS SEMANTIC MASK", src: data.images.mask_b64, accent: "text-sky-300" },
              ].map((panel) => (
                <div
                  key={panel.label}
                  className="overflow-hidden rounded-lg border border-white/[0.1] bg-[#0a0e14]"
                >
                  <div className="flex items-center justify-between border-b border-white/[0.07] px-2.5 py-1.5">
                    <span className={cn("font-mono-tabular text-[10px] tracking-wider", panel.accent)}>
                      {panel.label}
                    </span>
                  </div>
                  <div className="aspect-square w-full bg-black overflow-hidden">
                    <img src={panel.src} alt={panel.label} className="h-full w-full object-cover" />
                  </div>
                </div>
              ))}
            </motion.div>
          ) : (
            <motion.div
              key="zoom"
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18 }}
              className="grid grid-cols-2 gap-4 w-full max-w-[680px]"
            >
              {[
                { title: `T1 BEFORE (${zoomScale}×)`, src: data.images.t1_b64, overlay: false },
                { title: `T2 AFTER + MASK (${zoomScale}×)`, src: data.images.t2_b64, overlay: true },
              ].map((pane) => (
                <div
                  key={pane.title}
                  className="overflow-hidden rounded-lg border border-white/[0.12] bg-[#0a0e14]"
                >
                  <div className="border-b border-white/[0.08] px-3 py-1.5 font-mono-tabular text-[10.5px] text-slate-300">
                    {pane.title}
                  </div>
                  <div className="relative aspect-square overflow-hidden bg-black">
                    <img
                      src={pane.src}
                      alt={pane.title}
                      style={{ transform: `scale(${zoomScale})` }}
                      className="h-full w-full object-cover transition-transform duration-200"
                    />
                    {pane.overlay && effectiveOpacity > 0 && (
                      <img
                        src={hasRgbaOverlay ? data.images.overlay_rgba_b64! : data.images.overlay_b64}
                        alt="Overlay zoomed"
                        style={{ transform: `scale(${zoomScale})`, opacity: effectiveOpacity }}
                        className="absolute inset-0 h-full w-full object-cover transition-all duration-200"
                      />
                    )}
                  </div>
                </div>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Bottom Floating HUD Control Dock */}
      <div className="border-t border-white/[0.08] bg-[#070b10]/95 px-4 py-2.5 backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Mode Segmented Control */}
          <div className="inline-flex items-center rounded-md border border-white/[0.09] bg-[#0c1118] p-0.5">
            {(
              [
                { id: "compare", label: "Compare", icon: Columns2 },
                { id: "quad", label: "4-Panel", icon: Grid2x2 },
                { id: "zoom", label: "Zoom", icon: ZoomIn },
              ] as const
            ).map((m) => {
              const Icon = m.icon;
              const active = viewMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer",
                    active
                      ? "bg-white/[0.1] text-slate-100"
                      : "text-slate-400 hover:text-slate-200"
                  )}
                >
                  <Icon className={cn("h-3.5 w-3.5", active ? "text-sky-400" : "text-slate-500")} />
                  <span>{m.label}</span>
                </button>
              );
            })}
          </div>

          {/* Overlay Opacity or Zoom Scale Control */}
          <div className="flex items-center gap-3 min-w-[200px]">
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-mono-tabular transition-colors cursor-pointer",
                showOverlay
                  ? "border-sky-400/35 bg-sky-400/10 text-sky-300"
                  : "border-white/[0.09] bg-white/[0.03] text-slate-400"
              )}
            >
              {showOverlay ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              <span>MASK</span>
            </button>

            <div className="flex items-center gap-2 w-32">
              <Slider
                value={[maskOpacity]}
                min={0}
                max={100}
                step={2}
                disabled={!showOverlay}
                onValueChange={(vals) => setMaskOpacity(vals[0] ?? 78)}
              />
              <span className="font-mono-tabular text-[10.5px] text-slate-400 w-8 text-right">
                {showOverlay ? `${maskOpacity}%` : "OFF"}
              </span>
            </div>

            {viewMode === "zoom" && (
              <div className="inline-flex items-center rounded border border-white/[0.09] bg-[#0c1118] p-0.5 font-mono-tabular text-[10.5px]">
                {[1, 2, 3].map((z) => (
                  <button
                    key={z}
                    type="button"
                    onClick={() => setZoomScale(z)}
                    className={cn(
                      "rounded px-1.5 py-0.5 cursor-pointer",
                      zoomScale === z ? "bg-sky-400/20 text-sky-300" : "text-slate-400 hover:text-slate-200"
                    )}
                  >
                    {z}×
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Disciplined Semantic Legend */}
          <div className="flex items-center gap-3.5 text-[10.5px] font-mono-tabular text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-xs bg-red-400" />
              BLDG {data ? `${data.telemetry.bldg_px}px` : ""}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-xs bg-sky-400" />
              ROAD {data ? `${data.telemetry.road_px}px` : ""}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
