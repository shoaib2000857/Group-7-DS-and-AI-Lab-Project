"use client";

import React, { useState } from "react";
import { UploadCloud, Play } from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";

interface UploadDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onAnalyzeCustom: (payload: {
    t1_b64: string;
    t2_b64: string;
    pair_id: string;
    caption?: string;
  }) => Promise<void>;
}

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export function UploadDialog({ open, onOpenChange, onAnalyzeCustom }: UploadDialogProps) {
  const [t1File, setT1File] = useState<File | null>(null);
  const [t2File, setT2File] = useState<File | null>(null);
  const [t1Prev, setT1Prev] = useState<string | null>(null);
  const [t2Prev, setT2Prev] = useState<string | null>(null);
  const [captionOverride, setCaptionOverride] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const pickFile = async (slot: "t1" | "t2", file: File | undefined) => {
    if (!file) return;
    const url = await readAsDataUrl(file);
    if (slot === "t1") {
      setT1File(file);
      setT1Prev(url);
    } else {
      setT2File(file);
      setT2Prev(url);
    }
  };

  const handleRun = async () => {
    if (!t1Prev || !t2Prev) return;
    setSubmitting(true);
    try {
      const name1 = t1File?.name.replace(/\.[^.]+$/, "") || "T1";
      const name2 = t2File?.name.replace(/\.[^.]+$/, "") || "T2";
      await onAnalyzeCustom({
        t1_b64: t1Prev,
        t2_b64: t2Prev,
        pair_id: `custom/${name1}_vs_${name2}`,
        caption: captionOverride.trim() || undefined,
      });
      onOpenChange(false);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Upload Bitemporal Satellite Pair</DialogTitle>
          <DialogDescription>
            Provide co-registered before (T1) and after (T2) RGB imagery. Images are normalized to 256×256 and routed through the active hardware runtime.
          </DialogDescription>
        </DialogHeader>

        <div className="grid grid-cols-2 gap-3">
          {(
            [
              { slot: "t1" as const, label: "T1 · BEFORE", preview: t1Prev, file: t1File },
              { slot: "t2" as const, label: "T2 · AFTER", preview: t2Prev, file: t2File },
            ]
          ).map((box) => (
            <label
              key={box.slot}
              className="group relative flex flex-col items-center justify-center aspect-square rounded-lg border border-dashed border-white/[0.16] bg-[#06090e] hover:border-sky-400/50 transition-colors cursor-pointer overflow-hidden"
            >
              {box.preview ? (
                <>
                  <img src={box.preview} alt={box.label} className="h-full w-full object-cover" />
                  <span className="absolute bottom-2 left-2 right-2 truncate rounded bg-black/80 px-2 py-0.5 text-center font-mono-tabular text-[10px] text-slate-200">
                    {box.file?.name}
                  </span>
                </>
              ) : (
                <div className="flex flex-col items-center gap-2 p-4 text-center">
                  <UploadCloud className="h-6 w-6 text-slate-500 group-hover:text-sky-400 transition-colors" />
                  <span className="font-mono-tabular text-[11px] font-medium text-slate-300">
                    {box.label}
                  </span>
                  <span className="text-[10.5px] text-slate-500">PNG, JPG, WebP</span>
                </div>
              )}
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => pickFile(box.slot, e.target.files?.[0])}
              />
            </label>
          ))}
        </div>

        <div className="mt-3 space-y-1">
          <label className="font-mono-tabular text-[10px] uppercase tracking-wider text-slate-400">
            Optional Claim / Caption Override
          </label>
          <input
            value={captionOverride}
            onChange={(e) => setCaptionOverride(e.target.value)}
            placeholder="Leave empty for automatic captioning..."
            className="h-8 w-full rounded-md border border-white/[0.1] bg-[#06090e] px-2.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-400/60 focus:outline-none"
          />
        </div>

        <div className="mt-4 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!t1Prev || !t2Prev || submitting}
            onClick={handleRun}
          >
            <Play className="h-3.5 w-3.5" />
            <span>{submitting ? "Analyzing..." : "Execute Pipeline"}</span>
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
