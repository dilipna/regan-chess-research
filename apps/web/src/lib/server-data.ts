import { readFile } from "node:fs/promises";
import path from "node:path";
import { HELDOUT_PATH, withHeldoutQwen, type QwenHeldout } from "./heldout";
import { DATA3 } from "./three";

/** Read exported JSON from public/ at build time; keys are the public URL paths used by useJson. */
export async function preload(urls: string[]): Promise<Record<string, unknown>> {
  const out: Record<string, unknown> = {};
  const usesQwen = urls.some((u) => u === DATA3.movePrediction || u === DATA3.assistance || u === DATA3.bootstrap);
  await Promise.all(
    [...new Set(usesQwen ? [...urls, HELDOUT_PATH] : urls)].map(async (u) => {
      try {
        out[u] = JSON.parse(await readFile(path.join(process.cwd(), "public", u), "utf-8"));
      } catch {
        /* missing file: the client falls back to fetching */
      }
    }),
  );
  if (!usesQwen) return out;
  const merged = withHeldoutQwen(out, out[HELDOUT_PATH] as QwenHeldout | undefined);
  if (!urls.includes(HELDOUT_PATH)) delete merged[HELDOUT_PATH]; // used for the merge only: keep it out of the page
  return merged;
}
