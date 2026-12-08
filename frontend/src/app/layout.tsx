import type { Metadata } from "next";
import "./globals.css";
import { TopNav } from "@/components/top-nav";

export const metadata: Metadata = {
  title: "TerraWatch — Orbital Change Analysis & Verification Workbench",
  description:
    "Grounded satellite change detection, bitemporal captioning, and calibrated mask-first hybrid claim verification. IIT Madras BS DSAI Lab (BSDA4001) Group 7.",
};

const ADOBE_KIT_ID = process.env.NEXT_PUBLIC_ADOBE_FONTS_KIT_ID || "rro4vyl";

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="preconnect" href="https://use.typekit.net" crossOrigin="anonymous" />
        <link rel="stylesheet" href={`https://use.typekit.net/${ADOBE_KIT_ID}.css`} />
      </head>
      <body className="min-h-screen bg-[#05070a] text-slate-100 antialiased selection:bg-sky-400/25 selection:text-sky-200">
        <div className="flex min-h-screen flex-col">
          <TopNav />
          <main className="flex-1 flex flex-col">{children}</main>
        </div>
      </body>
    </html>
  );
}
