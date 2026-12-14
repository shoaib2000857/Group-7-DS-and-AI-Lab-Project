"use client";
import { useState, useRef, useEffect } from "react";
import {
  Columns2,
  SplitSquareHorizontal,
  Layers,
  Minus,
  Plus,
  Maximize,
  Minimize,
  RotateCcw,
  MoveHorizontal,
  Focus,
} from "lucide-react";
import type { AnalyzeResponse } from "@/lib/types";
export function SpatialViewport({
  data,
  focus,
}: {
  data: AnalyzeResponse;
  focus: number[] | null;
}) {
  const [view, choose] = useState(0),
    [alpha, opacity] = useState(60),
    [wipe, slide] = useState(50),
    [full, expand] = useState(false),
    [z, zoom] = useState(1),
    [pos, pan] = useState([0.5, 0.5]);
  const drag = useRef<number[] | undefined>(undefined),
    root = useRef<HTMLDivElement>(null);
  const { images: i, telemetry: t } = data;
  function reset() {
    zoom(1);
    pan([0.5, 0.5]);
  }
  function locate(box: number[]) {
    const [x, y, r, b] = box;
    zoom(Math.min(8, Math.max(1, 190 / Math.max(r - x, b - y))));
    pan([(x + r) / 512, (y + b) / 512]);
  }
  useEffect(() => {
    if (focus) locate(focus);
    else reset();
  }, [focus]);
  useEffect(() => {
    const fn = () => expand(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", fn);
    return () => document.removeEventListener("fullscreenchange", fn);
  }, []);
  const shift = pos.map((v) => Math.min(0, Math.max(1 - z, 0.5 - v * z)));
  const layer = (src: string, alt: string, mask = false) => (
    <div
      className="moving"
      style={{
        transform:
          "translate(" +
          shift[0] * 100 +
          "%," +
          shift[1] * 100 +
          "%) scale(" +
          z +
          ")",
      }}
    >
      <img draggable={false} src={src} alt={alt} />
      {mask && alpha > 0 && (
        <img
          draggable={false}
          className="tint"
          style={{ opacity: alpha / 100 }}
          src={i.mask_b64}
          alt="Predicted changes"
        />
      )}
      {focus && (
        <span
          className="box"
          style={{
            left: focus[0] / 2.56 + "%",
            top: focus[1] / 2.56 + "%",
            width: (focus[2] - focus[0]) / 2.56 + "%",
            height: (focus[3] - focus[1]) / 2.56 + "%",
          }}
        />
      )}
    </div>
  );
  const frame = (label: string, children: React.ReactNode) => (
    <div
      className="frame"
      onDoubleClick={() => z === 1 ? zoom(2) : reset()}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = [
          e.clientX,
          e.clientY,
          0.5 / z - shift[0] / z,
          0.5 / z - shift[1] / z,
        ];
      }}
      onLostPointerCapture={() => (drag.current = undefined)}
      onPointerMove={(e) => {
        if (!drag.current) return;
        const [x, y, a, b] = drag.current;
        pan([
          a + (x - e.clientX) / e.currentTarget.offsetWidth / z,
          b + (y - e.clientY) / e.currentTarget.offsetHeight / z,
        ]);
      }}
    >
      {children}
      <b>{label}</b>
    </div>
  );
  return (
    <section className="panel viewer" ref={root}>
      <svg width="0" height="0" style={{ position: "absolute" }}>
        <filter id="cut" colorInterpolationFilters="sRGB">
          <feColorMatrix values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 2 2 0 0 -0.31" />
        </filter>
      </svg>
      <div className="row tools">
        <div className="seg">
          {[Columns2, SplitSquareHorizontal, Layers].map((Icon, n) => (
            <button key={n} aria-pressed={view === n} onClick={() => choose(n)}>
              <Icon />
              {["Side by side", "Swipe", "Mask"][n]}
            </button>
          ))}
        </div>
        <div className="group">
          <button
            title="Zoom out"
            disabled={z <= 1}
            onClick={() => zoom(Math.max(1, z / 1.5))}
          >
            <Minus />
          </button>
          <strong>{Math.round(z * 100)}%</strong>
          <button
            title="Zoom in"
            disabled={z >= 8}
            onClick={() => zoom(Math.min(8, z * 1.5))}
          >
            <Plus />
          </button>
          <button title="Reset view" onClick={reset}>
            <RotateCcw />
          </button>
          <button
            title="Full screen"
            onClick={() =>
              full
                ? document.exitFullscreen()
                : root.current?.requestFullscreen()
            }
          >
            {full ? <Minimize /> : <Maximize />}
          </button>
        </div>
      </div>
      <div className={"canvas v" + view} key={view}>
        {view === 0 ? (
          <>
            {frame("Before", layer(i.t1_b64, "Earlier image"))}
            {frame("After", layer(i.t2_b64, "Later image", true))}
          </>
        ) : view === 1 ? (
          frame(
            "Before",
            <>
              {layer(i.t2_b64, "Later image", true)}
              <div
                className="clip"
                style={{ clipPath: "inset(0 " + (100 - wipe) + "% 0 0)" }}
              >
                {layer(i.t1_b64, "Earlier image")}
              </div>
              <b className="right">After</b>
              <div className="divider" style={{ left: wipe + "%" }}>
                <MoveHorizontal />
              </div>
              <input
                aria-label="Swipe between dates"
                type="range"
                value={wipe}
                onPointerDown={(e) => e.stopPropagation()}
                onChange={(e) => slide(+e.target.value)}
              />
            </>,
          )
        ) : (
          frame("Predicted mask", layer(i.mask_b64, "Predicted mask"))
        )}
      </div>
      <div className="row legend">
        <span>
          <i />
          Building <i />
          Road
        </span>
        {view !== 2 && (
          <label>
            <button
              aria-pressed={!!alpha}
              onClick={() => opacity(alpha ? 0 : 60)}
            >
              <Layers />
              Overlay
            </button>
            <input
              type="range"
              aria-label="Overlay opacity"
              value={alpha}
              onChange={(e) => opacity(+e.target.value)}
            />
            {alpha}%
          </label>
        )}
      </div>
      <div className="row foot">
        <small>Double-click to zoom · Drag to pan</small>
        <button
          disabled={!data.claims.length}
          onClick={() => locate(focus || data.claims[0].bbox)}
        >
          <Focus />
          Focus region
        </button>
      </div>
      <div className="stats">
        {[
          ["Changed area", t.changed_pct.toFixed(2) + "%"],
          ["Building", t.bldg_px.toLocaleString() + " px"],
          ["Road", t.road_px.toLocaleString() + " px"],
          ["Processing", Math.round(t.total_ms) + " ms"],
        ].map(([a, b]) => (
          <div key={a}>
            <small>{a}</small>
            <strong>{b}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}
