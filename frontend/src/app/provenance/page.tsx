"use client";

import React, { useEffect, useState } from "react";
import {
  Check,
  Copy,
  Cpu,
  ExternalLink,
  HardDrive,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { CHECKPOINT_REGISTRY_SUMMARY } from "@/lib/benchmarks";
import type { StatusResponse } from "@/lib/types";

const CURL_SNIPPETS = [
  {
    title: "1. Health & Detected Hardware Profile",
    cmd: `curl -s http://127.0.0.1:8000/health | python -m json.tool`,
  },
  {
    title: "2. Analyze Held-Out Test Pair with Live Stress Perturbation",
    cmd: `curl -s -X POST http://127.0.0.1:8000/analyze \\\n  -H "Content-Type: application/json" \\\n  -d '{"pair_file":"test_000175.png","perturbation":"blur_r1.0"}'`,
  },
  {
    title: "3. Upload Custom Bitemporal Images via Multipart /predict",
    cmd: `curl -s -X POST http://127.0.0.1:8000/predict \\\n  -F "t1=@T1.png" -F "t2=@T2.png" -F "perturbation=clean"`,
  },
  {
    title: "4. One-Command Pretrained Reproducibility Pipeline",
    cmd: `python scripts/download_checkpoints.py --selected-only\npython scripts/reproduce_all.py`,
  },
];

export default function ProvenancePage() {
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    fetch("/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setStatus(d))
      .catch(() => {});
  }, []);

  const copyText = (key: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  return (
    <div className="mx-auto w-full max-w-[1360px] px-6 py-7 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/[0.08] pb-5">
        <div>
          <div className="font-mono-tabular text-[10.5px] uppercase tracking-[0.14em] text-sky-400">
            Cryptographic Provenance &amp; Runtime Telemetry
          </div>
          <h1 className="mt-1 font-display text-2xl font-semibold tracking-tight text-slate-100">
            API Reference, Hardware Profile &amp; SHA-256 Registry
          </h1>
          <p className="mt-1 text-xs text-slate-400 max-w-2xl leading-relaxed">
            Every frozen checkpoint is cryptographically verified by SHA-256 against configs/model_registry.json prior to inference. Weights are hosted externally on Google Drive and fetched automatically via scripts/download_checkpoints.py.
          </p>
        </div>
        <a href="/docs" target="_blank" rel="noreferrer">
          <Button variant="primary">
            <span>Open Interactive Swagger Docs</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </Button>
        </a>
      </div>

      {/* Live Runtime Status Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
              Active Compute Backend
            </span>
            <Cpu className="h-4 w-4 text-sky-400" />
          </div>
          <div className="font-display text-lg font-semibold text-slate-100 uppercase">
            {status ? status.hardware.selected_backend : "Loading..."}
          </div>
          <div className="font-mono-tabular text-[11px] text-slate-400 truncate">
            {status ? status.hardware.device_name : "—"}
          </div>
          <div className="pt-1 flex flex-wrap gap-1.5">
            {(status?.hardware.available_backends || []).map((b) => (
              <Badge key={b} variant="neutral">{b}</Badge>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
              Inference Mode &amp; Framework
            </span>
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="font-display text-lg font-semibold text-slate-100">
            {status ? status.mode : "Loading..."}
          </div>
          <div className="font-mono-tabular text-[11px] text-slate-400">
            ASGI: {status?.framework || "—"} · Kernel: {status?.hardware.kernel_mode || "—"}
          </div>
          <div className="font-mono-tabular text-[10.5px] text-slate-500">
            Bundled Samples: {status?.sample_count ?? 8} · Audit Entries: {status?.audit_entry_count ?? 0}
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
              External Checkpoint Mirror
            </span>
            <HardDrive className="h-4 w-4 text-amber-400" />
          </div>
          <div className="font-display text-lg font-semibold text-slate-100">
            12 Frozen M4 Checkpoints
          </div>
          <div className="font-mono-tabular text-[11px] text-slate-400">
            Google Drive + Optional HF Hub Mirror
          </div>
          <a
            href="https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 font-mono-tabular text-[11px] text-sky-400 hover:text-sky-300"
          >
            <span>Open Drive Folder</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </div>

      {/* SHA-256 Checkpoint Registry Table */}
      <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] overflow-hidden">
        <div className="flex items-center justify-between border-b border-white/[0.08] px-5 py-3.5">
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-100">
              Frozen Checkpoint SHA-256 Registry{" "}
              <code className="font-mono-tabular text-xs font-normal text-sky-300">
                configs/model_registry.json
              </code>
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Primary deployment checkpoints plus full Milestone 4 architectural and ablation baselines.
            </p>
          </div>
          <Badge variant="accept">CRYPTOGRAPHICALLY PINNED</Badge>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] bg-[#070a0f] font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
                <th className="px-5 py-2.5">Checkpoint</th>
                <th className="px-4 py-2.5">Role</th>
                <th className="px-4 py-2.5">Architecture</th>
                <th className="px-4 py-2.5 text-right">Size (MiB)</th>
                <th className="px-4 py-2.5">SHA-256 Digest</th>
                <th className="px-4 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05] font-mono-tabular text-[11.5px]">
              {CHECKPOINT_REGISTRY_SUMMARY.map((ckpt) => {
                const isSel = ckpt.role.startsWith("Selected");
                return (
                  <tr key={ckpt.name} className="hover:bg-white/[0.025] transition-colors">
                    <td className="px-5 py-2.5 font-medium text-slate-100">{ckpt.name}</td>
                    <td className="px-4 py-2.5">
                      <Badge variant={isSel ? "sky" : "neutral"}>{ckpt.role}</Badge>
                    </td>
                    <td className="px-4 py-2.5 text-slate-400">{ckpt.arch}</td>
                    <td className="px-4 py-2.5 text-right text-slate-300">{ckpt.sizeMiB.toFixed(2)}</td>
                    <td className="px-4 py-2.5 text-emerald-300/90">
                      {ckpt.sha256.slice(0, 16)}…{ckpt.sha256.slice(-8)}
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => copyText(ckpt.name, ckpt.sha256)}
                        className="inline-flex items-center gap-1 rounded border border-white/[0.09] bg-white/[0.03] px-2 py-1 text-[10px] text-slate-300 hover:bg-white/[0.08] cursor-pointer"
                      >
                        {copiedKey === ckpt.name ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-400" />
                            <span>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3 text-slate-400" />
                            <span>Copy SHA</span>
                          </>
                        )}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* REST API Quickstart Commands */}
      <div className="rounded-xl border border-white/[0.08] bg-[#0a0e14] p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Terminal className="h-4 w-4 text-sky-400" />
          <h2 className="font-display text-sm font-semibold text-slate-100">
            REST API &amp; CLI Quickstart
          </h2>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          {CURL_SNIPPETS.map((item) => (
            <div
              key={item.title}
              className="rounded-lg border border-white/[0.08] bg-[#06090e] overflow-hidden"
            >
              <div className="flex items-center justify-between border-b border-white/[0.07] px-3.5 py-2">
                <span className="text-[11.5px] font-medium text-slate-300">{item.title}</span>
                <button
                  type="button"
                  onClick={() => copyText(item.title, item.cmd)}
                  className="inline-flex items-center gap-1 font-mono-tabular text-[10px] text-slate-400 hover:text-slate-100 cursor-pointer"
                >
                  {copiedKey === item.title ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 font-mono-tabular text-[11px] text-sky-300/95 overflow-x-auto leading-relaxed">
                <code>{item.cmd}</code>
              </pre>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
