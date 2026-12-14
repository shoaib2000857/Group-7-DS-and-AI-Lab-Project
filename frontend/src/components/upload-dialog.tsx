"use client";
import { useState } from "react";
import { ImagePlus, ArrowRight } from "lucide-react";
import { Modal } from "./top-nav";
export type RequestPair = {
  pair_file?: string;
  random_sample?: boolean;
  pair_id?: string;
  t1_b64?: string;
  t2_b64?: string;
  caption?: string;
};
export function UploadDialog({
  close,
  run,
  replay,
}: {
  close: () => void;
  run: (p: RequestPair) => void;
  replay: boolean;
}) {
  const [pics, set] = useState<(HTMLImageElement | undefined)[]>([]),
    [error, fail] = useState("");
  return (
    <Modal title="Compare your images" close={close}>
      <p>
        Choose two aligned RGB views of the same place, with the same
        dimensions. For best results use 256 × 256 tiles at 0.5 m per pixel.
      </p>
      {replay && (
        <p className="notice">
          Sample mode uses basic pixel differences for uploads. Verify
          highlights manually.
        </p>
      )}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const [a, b] = pics;
          if (!a || !b) return;
          if (a.width !== b.width || a.height !== b.height)
            return fail("Choose images with matching dimensions.");
          const f = new FormData(e.currentTarget);
          run({
            pair_id:
              "custom/" + String(f.get("name")).trim() + "-" + Date.now(),
            t1_b64: a.src,
            t2_b64: b.src,
            caption: String(f.get("caption")).trim() || undefined,
          });
        }}
      >
        <div className="pair">
          {["Before · Earlier", "After · Later"].map((t, i) => (
            <label className="pick" key={t}>
              {t}
              {pics[i] ? <img src={pics[i]?.src} alt={t} /> : <ImagePlus />}
              <input
                type="file"
                accept="image/png,image/jpeg"
                required
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  set((old) => {
                    const list = Array.from(old);
                    list[i] = undefined;
                    return list;
                  });
                  if (!file) return;
                  const input = e.target,
                    reader = new FileReader();
                  reader.onload = () => {
                    const image = new Image();
                    image.onload = () => {
                      if (input.files?.[0] === file) {
                        fail("");
                        set((old) => {
                          const list = Array.from(old);
                          list[i] = image;
                          return list;
                        });
                      }
                    };
                    image.onerror = () =>
                      fail("Choose a readable PNG or JPEG.");
                    image.src = String(reader.result);
                  };
                  reader.readAsDataURL(file);
                }}
              />
            </label>
          ))}
        </div>
        <label>
          Case name
          <input
            name="name"
            required
            pattern=".*\S.*"
            maxLength={48}
            placeholder="e.g. West district"
          />
        </label>
        <label>
          Statement to check (optional)
          <input
            name="caption"
            placeholder="Leave blank for automatic analysis"
          />
        </label>
        <p role="alert">{error}</p>
        <button className="primary" disabled={!pics[0] || !pics[1]}>
          Analyze images <ArrowRight />
        </button>
      </form>
    </Modal>
  );
}
