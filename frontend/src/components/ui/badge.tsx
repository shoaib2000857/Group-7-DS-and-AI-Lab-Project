import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded px-2 py-0.5 text-[10.5px] font-medium tracking-wider uppercase font-mono-tabular border",
  {
    variants: {
      variant: {
        neutral: "bg-white/[0.04] text-slate-300 border-white/[0.09]",
        sky: "bg-sky-400/10 text-sky-300 border-sky-400/30",
        accept: "bg-emerald-500/12 text-emerald-300 border-emerald-500/30",
        defer: "bg-amber-500/12 text-amber-300 border-amber-500/30",
        reject: "bg-red-500/12 text-red-300 border-red-500/30",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
