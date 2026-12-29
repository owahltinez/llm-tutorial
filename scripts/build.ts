import { cp, exists, rm } from "node:fs/promises";
import type { Vocabulary } from "../src/tokenizer/encoder";
import { byteChars } from "../src/tokenizer/merges";

const MODEL =
  "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18";
const CACHE = ".cache/mistral-5";
const PAGES = ["index", "tokenizer/index"];

async function download(name: string) {
  const path = `${CACHE}/${name}`;
  if (!(await exists(path))) {
    const response = await fetch(`${MODEL}/${name}`);
    if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
    await Bun.write(path, response);
  }
  return Bun.file(path);
}

/** Keeps only what the page needs from Mistral's tokenizer file. */
export async function fetchVocabulary(): Promise<Vocabulary> {
  const { config, vocab } = await (await download("tekken.json")).json();
  const firstId: number = config.default_num_special_tokens;
  const used: { token_bytes: string }[] = vocab.slice(
    0,
    config.default_vocab_size - firstId,
  );
  return {
    pattern: config.pattern,
    firstId,
    pieces: used.map(({ token_bytes }) =>
      byteChars(Buffer.from(token_bytes, "base64")).join(""),
    ),
  };
}

if (import.meta.main) {
  await rm("dist", { recursive: true, force: true });
  await Bun.build({
    entrypoints: PAGES.map((page) => `web/${page}.ts`),
    outdir: "dist",
    format: "iife",
    minify: true,
  });
  for (const page of PAGES) await cp(`web/${page}.html`, `dist/${page}.html`);
  await cp("web/theme.css", "dist/theme.css");
  await Bun.write(
    "dist/mistral/vocabulary.json",
    JSON.stringify(await fetchVocabulary()),
  );
  await Bun.write("dist/mistral/LICENSE.md", await download("LICENSE.md"));
}
