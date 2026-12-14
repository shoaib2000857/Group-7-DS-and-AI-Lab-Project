import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  return `${ms.toFixed(1)} ms`;
}

export function formatArea(px: number | null | undefined, gsdM = 0.5): string {
  if (px === null || px === undefined || Number.isNaN(px)) return "—";
  const m2 = px * gsdM * gsdM;
  if (m2 >= 1000) return `${(m2 / 1000).toFixed(2)}k m²`;
  return `${m2.toFixed(1)} m²`;
}
