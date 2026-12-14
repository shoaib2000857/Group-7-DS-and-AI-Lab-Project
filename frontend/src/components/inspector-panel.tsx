"use client";
import { useState } from "react";
import {
  CheckCircle2,
  Clock3,
  XCircle,
  Building2,
  Trees,
  Route,
  Scan,
  ChevronDown,
  ArrowRight,
  LocateFixed,
} from "lucide-react";
import { Modal } from "./top-nav";
import type { AnalyzeResponse, ClaimItem, ReviewEntry } from "@/lib/types";
const names = { accept: "Accepted", reject: "Rejected", defer: "Deferred" };
function title(c: ClaimItem) {
  if (c.object === "scene") return "No change";
  if (c.object === "vegetation" && /woods/i.test(c.source_span)) return "Woodland setting";
  const count = Number(c.quantity);
  const object = c.object || "change";
  const plural = count > 1 || ["few", "many", "several"].includes(String(c.quantity));
  const noun = plural && ["building","road"].includes(object) ? object+"s" : object;
  return [count > 1 ? count : null, noun, c.action, c.location && c.location !== "relational" ? "("+c.location.replace(/^(in |at )?(the )?/i,"")+")" : null]
    .filter(Boolean).join(" ").replaceAll("_", " ").replace(/^./, x=>x.toUpperCase());
}
export function InspectorPanel({
  data: d,
  onFocus,
}: {
  data: AnalyzeResponse;
  onFocus: (box: number[] | null) => void;
}) {
  const [open, set] = useState(-1),
    [claim, edit] = useState<ClaimItem>(),
    [saved, save] = useState<ReviewEntry>(),
    [err, error] = useState(""),
    [busy, wait] = useState(false);
  const outcome = d.overall_outcome,
    ask = d.claims.filter((c) => c.decision.outcome === "defer"),
    yes = d.claims.filter((c) => c.decision.outcome === "accept");
  const Icon = { accept: CheckCircle2, defer: Clock3, reject: XCircle }[
    outcome
  ];
  function review(c: ClaimItem) {
    edit(c);
    error("");
  }
  return (
    <section className="panel findings">
      <div className="row">
        <h2>Case assessment</h2>
        <span className={"pill " + outcome}>
          <Icon />
          {outcome === "defer" ? "Needs review" : names[outcome]}
        </span>
      </div>
      <blockquote>“{d.generated_caption}”</blockquote>
      <p>
        {ask.length
          ? yes.some(c=>c.object==="building") && ask.length===1 && title(ask[0])==="Woodland setting"
            ? "The AI accepted the building change. The case remains deferred because the woodland description needs your review."
            : "The AI deferred the case. Review " + (ask.length===1 ? "the uncertain finding" : "each uncertain finding") + " below and record your decision."
          : outcome === "accept"
            ? "The AI accepted the findings below. You can still record a correction."
            : outcome === "reject"
              ? "The image evidence conflicts with the description. Check the findings below."
              : "Inspect the image pair before drawing a conclusion."}
      </p>
      <h3>
        Individual findings <small>({d.claims.length})</small>
      </h3>
      {d.claims.map((c, n) => {
        const o = c.decision.outcome,
          I =
            c.object === "building"
              ? Building2
              : c.object === "vegetation"
                ? Trees
                : c.object === "road"
                  ? Route
                  : Scan;
        return (
          <article key={c.claim_id}>
            <button
              className="row finding"
              aria-expanded={open === n}
              onClick={() => {
                set(open === n ? -1 : n);
                onFocus(open === n ? null : [...c.bbox]);
              }}
            >
              <I />
              <strong>{title(c)}</strong>
              <span className={"pill " + o}>{names[o]}</span>
              <ChevronDown />
            </button>
            <p>
              {c.plain_explanation
                ?.replace(
                  /^(Human review required|Confirmed|Flagged as likely incorrect|Flagged as unsupported): /i,
                  "",
                )
                .replace(/^./, (s) => s.toUpperCase()) ||
                "Inspect both images to assess this statement."}
            </p>
            {open === n && (
              <div className="reveal">
                <div className="pair">
                  {[c.crop_t1_b64, c.crop_t2_b64].map((src, j) => (
                    <div key={j}>
                      <img src={src} alt={j ? "Later crop" : "Earlier crop"} />
                      {j ? "After" : "Before"}
                    </div>
                  ))}
                </div>
                <small>
                  AI decision score ·{" "}
                  {(100 * c.decision.probabilities[o]).toFixed(1)}% · {names[o]}
                </small>
                <small>Image region · {c.bbox.join(", ")} px</small>
                <small>Structural change in crop: {c.witness.visible_change == null ? "Unclear" : c.witness.visible_change ? "Visible" : "Not detected"}</small><small>Source wording · {c.source_span}</small>
                <button onClick={() => onFocus([...c.bbox])}>
                  <LocateFixed />
                  Show region
                </button>
              </div>
            )}
            {saved?.claim_id === c.claim_id && (
              <small role="status">
                Saved to history · {saved.reviewer} chose {saved.human_action}
              </small>
            )}
            <button
              className={o === "defer" ? "primary wide" : "textBtn"}
              onClick={() => review(c)}
            >
              {o === "defer" ? "Review finding" : "Record a decision"}
              <ArrowRight />
            </button>
          </article>
        );
      })}
      {claim && (
        <Modal
          title="Review finding"
          close={() => {
            if (!busy) edit(undefined);
          }}
        >
          <h3>
            {title(claim)} · AI {names[claim.decision.outcome].toLowerCase()}
          </h3>
          <p>{claim.plain_explanation}</p><small>{claim.source_span}</small>
          <div className="pair">
            {[claim.crop_t1_b64, claim.crop_t2_b64].map((s, i) => (
              <div key={i}>
                <img src={s} alt={i ? "After crop" : "Before crop"} />
                {i ? "After" : "Before"}
              </div>
            ))}
          </div>
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (busy) return;
              wait(true);
              error("");
              try {
                const fields = Object.fromEntries(
                  new FormData(e.currentTarget),
                );
                const res = await fetch("/api/review", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({
                    ...fields,
                    pair_id: d.pair_id,
                    claim_id: claim.claim_id,
                    claim_text: title(claim) + " | " + claim.source_span,
                    model_verdict: claim.decision.outcome,
                    mode: d.mode,
                    perturbation: d.perturbation,
                  }),
                });
                if (!res.ok) throw Error();
                save(await res.json());
                edit(undefined);
              } catch {
                error(
                  "Could not confirm the save. Check review history before retrying.",
                );
              } finally {
                wait(false);
              }
            }}
          >
            <fieldset>
              <legend>Your decision</legend>
              {["Accept", "Reject", "Request further review"].map((a) => (
                <label key={a}>
                  <input required type="radio" name="human_action" value={a} />
                  {a}
                </label>
              ))}
            </fieldset>
            <label>
              Reviewer
              <input
                name="reviewer"
                required
                pattern=".*\S.*"
                maxLength={120}
                placeholder="Your name"
              />
            </label>
            <label>
              Reason or correction
              <textarea
                name="notes"
                required
                maxLength={1500}
                placeholder="Describe what you see in the images."
                onChange={(e) =>
                  e.target.setCustomValidity(
                    e.target.value.trim() ? "" : "Enter a reason",
                  )
                }
              />
            </label>
            <small>The original AI decision stays in the record.</small>
            <p role="alert">{err}</p>
            <button disabled={busy} className="primary">
              {busy ? "Saving…" : "Save review"}
            </button>
          </form>
        </Modal>
      )}
    </section>
  );
}
