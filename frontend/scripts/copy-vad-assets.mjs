// Copies the Silero VAD model + worklet and the onnxruntime-web wasm runtime
// into public/vad so @ricky0123/vad-web loads them locally instead of a CDN.
import { mkdir, readdir, copyFile, access } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const destDir = path.resolve(root, "public/vad");

const vadDist = path.resolve(root, "node_modules/@ricky0123/vad-web/dist");
const ortDist = path.resolve(root, "node_modules/onnxruntime-web/dist");

async function exists(p) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

async function copyMatching(srcDir, predicate) {
  if (!(await exists(srcDir))) {
    console.warn(`[copy-vad-assets] skip: ${srcDir} not found`);
    return 0;
  }
  const entries = await readdir(srcDir);
  let count = 0;
  for (const name of entries) {
    if (!predicate(name)) continue;
    await copyFile(path.join(srcDir, name), path.join(destDir, name));
    count += 1;
  }
  return count;
}

async function main() {
  await mkdir(destDir, { recursive: true });

  const vadCount = await copyMatching(
    vadDist,
    (name) => name.endsWith(".onnx") || name === "vad.worklet.bundle.min.js",
  );
  const ortCount = await copyMatching(
    ortDist,
    (name) =>
      name.startsWith("ort-") &&
      (name.endsWith(".wasm") || name.endsWith(".mjs")),
  );

  console.log(
    `[copy-vad-assets] copied ${vadCount} VAD + ${ortCount} ort files to public/vad`,
  );
}

main().catch((err) => {
  console.error("[copy-vad-assets] failed:", err);
  process.exit(1);
});
