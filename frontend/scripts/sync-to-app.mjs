import fs from "node:fs";
import path from "node:path";

const outDir = path.resolve("out");
const appDir = path.resolve("..", "app");

if (!fs.existsSync(outDir)) {
  console.error("Missing frontend/out directory. Run `npm run build` first.");
  process.exit(1);
}

// Keep app/README.md intact while replacing built static web assets cleanly
const keepFiles = new Set(["README.md"]);
if (fs.existsSync(appDir)) {
  for (const entry of fs.readdirSync(appDir)) {
    if (keepFiles.has(entry)) continue;
    fs.rmSync(path.join(appDir, entry), { recursive: true, force: true });
  }
} else {
  fs.mkdirSync(appDir, { recursive: true });
}

fs.cpSync(outDir, appDir, { recursive: true });
console.log(`Synced Next.js static export (${outDir}) -> (${appDir})`);
