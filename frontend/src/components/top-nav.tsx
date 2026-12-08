"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Cpu,
  Download,
  ExternalLink,
  Layers,
  ShieldCheck,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { StatusResponse } from "@/lib/types";

const NAV_LINKS = [
  { href: "/", label: "Mission Workbench", icon: Layers },
  { href: "/analytics/", label: "Benchmarks", icon: BarChart3 },
  { href: "/provenance/", label: "API & Provenance", icon: ShieldCheck },
];

export function TopNav() {
  const pathname = usePathname() || "/";
  const [status, setStatus] = useState<StatusResponse | null>(null);

  useEffect(() => {
    let alive = true;
    fetch("/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d) setStatus(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  const backendLabel = status
    ? `${status.hardware.selected_backend.toUpperCase()} · ${status.mode.replaceAll("_", " ")}`
    : "CONNECTING";

  const isLiveGpu = status?.hardware?.selected_backend === "cuda";

  return (
    <header className="sticky top-0 z-40 h-[52px] w-full border-b border-white/[0.08] bg-[#06090e]/95 backdrop-blur-md">
      <div className="flex h-full items-center justify-between px-4 gap-4">
        {/* Left: Aerospace Identity */}
        <div className="flex items-center gap-3 min-w-0">
          <Link href="/" className="flex items-center gap-2.5 group">
            <div className="relative flex h-7 w-7 items-center justify-center rounded-md border border-white/[0.12] bg-white/[0.03] group-hover:border-sky-400/40 transition-colors">
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                className="text-sky-400"
              >
                <circle cx="12" cy="12" r="8.5" stroke="currentColor" strokeWidth="1.4" strokeOpacity="0.45" />
                <circle cx="12" cy="12" r="3.2" stroke="currentColor" strokeWidth="1.6" />
                <path d="M12 2v3.5M12 18.5V22M2 12h3.5M18.5 12H22" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
            </div>
            <div className="flex flex-col leading-none">
              <div className="flex items-center gap-2">
                <span className="font-display text-[14px] font-semibold tracking-[0.06em] uppercase text-slate-100">
                  TerraWatch
                </span>
                <span className="hidden sm:inline-block rounded bg-white/[0.05] px-1.5 py-0.5 font-mono-tabular text-[9.5px] tracking-wider text-slate-400 border border-white/[0.08]">
                  M6 · BSDA4001
                </span>
              </div>
              <span className="hidden md:inline-block text-[10px] text-slate-500 tracking-wide mt-0.5">
                Orbital Change Analysis &amp; Claim Verification
              </span>
            </div>
          </Link>

          <div className="hidden lg:block h-5 w-px bg-white/[0.08] mx-1" />

          {/* Center-Left Navigation Tabs */}
          <nav className="flex items-center gap-1" aria-label="Primary Navigation">
            {NAV_LINKS.map((item) => {
              const normPath = pathname.endsWith("/") ? pathname : `${pathname}/`;
              const normHref = item.href.endsWith("/") ? item.href : `${item.href}/`;
              const active = normPath === normHref;
              const Icon = item.icon;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={cn(
                    "relative flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[12px] font-medium transition-colors",
                    active ? "text-slate-100" : "text-slate-400 hover:text-slate-200"
                  )}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-active-pill"
                      transition={{ type: "spring", stiffness: 450, damping: 36 }}
                      className="absolute inset-0 rounded-md bg-white/[0.07] border border-white/[0.11]"
                    />
                  )}
                  <Icon className={cn("relative z-10 h-3.5 w-3.5", active ? "text-sky-400" : "text-slate-500")} />
                  <span className="relative z-10">{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Right: Telemetry & Utility Controls */}
        <div className="flex items-center gap-2 shrink-0">
          <div className="hidden xl:flex items-center gap-2 rounded-md border border-white/[0.08] bg-[#0a0e14] px-2.5 py-1">
            <span
              className={cn(
                "h-1.5 w-1.5 rounded-full",
                status ? (isLiveGpu ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.75)]" : "bg-sky-400") : "bg-amber-400 animate-pulse"
              )}
            />
            <Cpu className="h-3 w-3 text-slate-400" />
            <span className="font-mono-tabular text-[10.5px] uppercase tracking-wider text-slate-300">
              {backendLabel}
            </span>
          </div>

          {status?.checkpoint_shas?.det_sha12 && (
            <div
              className="hidden 2xl:flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-[#0a0e14] px-2.5 py-1 font-mono-tabular text-[10.5px] text-slate-400"
              title="SHA-256 Frozen Checkpoint Digests"
            >
              <Activity className="h-3 w-3 text-emerald-400" />
              <span>D03:{status.checkpoint_shas.det_sha12.slice(0, 8)}</span>
              <span className="text-slate-600">/</span>
              <span>C06:{(status.checkpoint_shas.cap_sha12 || "c5b80d6b").slice(0, 8)}</span>
            </div>
          )}

          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-white/[0.09] bg-white/[0.03] px-2.5 text-[11px] font-medium text-slate-300 hover:bg-white/[0.07] hover:text-white transition-colors"
          >
            <span>OpenAPI</span>
            <ExternalLink className="h-3 w-3 text-slate-400" />
          </a>

          <a
            href="/api/export"
            download="terrawatch_audit_bundle.json"
            className="hidden sm:inline-flex h-7 items-center gap-1.5 rounded-md border border-sky-400/30 bg-sky-400/10 px-2.5 text-[11px] font-medium text-sky-300 hover:bg-sky-400/20 transition-colors"
          >
            <Download className="h-3 w-3" />
            <span>Export</span>
          </a>
        </div>
      </div>
    </header>
  );
}
