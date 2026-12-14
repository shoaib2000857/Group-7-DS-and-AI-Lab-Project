"use client";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  ChartNoAxesCombined,
  ScanLine,
  Server,
  History,
  X,
  Download,
} from "lucide-react";
import type { ReviewEntry } from "@/lib/types";
import * as Dialog from "@radix-ui/react-dialog";
export function Modal({
  title,
  children,
  close,
}: {
  title: string;
  children: React.ReactNode;
  close: () => void;
}) {
  return (
    <Dialog.Root
      open
      onOpenChange={(v) => {
        if (!v) close();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content aria-describedby={undefined} className="modal">
          <div className="row">
            <Dialog.Title>{title}</Dialog.Title>
            <Dialog.Close aria-label="Close">
              <X />
            </Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
export function TopNav() {
  const path = usePathname(),
    [show, set] = useState(false);
  return (
    <header>
      <div className="shell row">
        <a href="/" className="logo">
          <svg
            width="36"
            height="36"
            viewBox="0 0 36 36"
            fill="none"
            stroke="#67edc3"
            strokeWidth="2.6"
            strokeLinejoin="round"
          >
            <path d="M2 13 18 4l16 9-16 9z" fill="#2c8978" />
            <path d="m2 19 16 9 16-9M2 25l16 9 16-9" />
            <path d="m10 17 16-9" />
          </svg>
          TerraWatch
        </a>
        <nav>
          {(
            [
              ["/", "Workspace", ScanLine],
              ["/analytics", "Performance", ChartNoAxesCombined],
              ["/provenance", "System", Server],
            ] as const
          ).map(([url, label, Icon]) => (
            <a
              key={url}
              href={url === "/" ? url : url + "/"}
              aria-current={
                (path.replace(/\/$/, "") || "/") === url ? "page" : undefined
              }
            >
              <Icon />
              {label}
            </a>
          ))}
        </nav>
        <button onClick={() => set(true)}>
          <History />
          Review history
        </button>
      </div>
      {show && <HistoryPanel close={() => set(false)} />}
    </header>
  );
}
function HistoryPanel({ close }: { close: () => void }) {
  const [items, set] = useState<ReviewEntry[]>(),
    [q, search] = useState(""),
    [err, error] = useState(false);
  useEffect(() => {
    fetch("/api/reviews?limit=500")
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then(set)
      .catch(() => error(true));
  }, []);
  const rows = items?.filter((i) =>
    [i.pair_id, i.reviewer, i.notes, i.claim_text, i.human_action]
      .join(" ")
      .toLowerCase()
      .includes(q.toLowerCase()),
  );
  return (
    <Modal title="Review history" close={close}>
      <div className="row">
        <input
          placeholder="Search recent reviews"
          aria-label="Search recent reviews"
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        <a className="btn" href="/api/export" download>
          <Download />
          Export
        </a>
      </div>
      <small>Latest 500 records · Newest first</small>
      {err
        ? "Could not load history. Reopen to retry."
        : !rows
          ? "Loading…"
          : !rows.length
            ? "No matching reviews."
            : rows.map((i) => (
                <article key={i.id}>
                  <small>
                    {i.pair_id} · {new Date(i.ts).toLocaleString()} ·{" "}
                    {i.perturbation}
                  </small>
                  <h3>{i.claim_text || "Case review"}</h3>
                  <p>
                    AI: {i.model_verdict} · {i.reviewer}:{" "}
                    <strong>{i.human_action}</strong>
                  </p>
                  {i.notes}
                  <small>
                    {i.claim_id} · {i.mode}
                  </small>
                </article>
              ))}
    </Modal>
  );
}
