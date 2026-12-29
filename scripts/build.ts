import { cp, exists, rm } from "node:fs/promises";
import type { Vocabulary } from "../src/tokenizer/encoder";
import { byteChars } from "../src/tokenizer/merges";
import { CHAPTERS } from "../web/chapters";

const MODEL =
  "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18";
const CACHE = ".cache/mistral-5";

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

/** Puts each chapter's screens into the shared layout. */
async function writeChapters() {
  const layout = await Bun.file("web/layout.html").text();
  for (const [i, { path, title, about }] of CHAPTERS.entries()) {
    const next = CHAPTERS[i + 1];
    const values: Record<string, string> = {
      TITLE: title,
      ABOUT: about,
      NEXT_PATH: next ? `${next.path}/` : "",
      NEXT_LABEL: next ? "Next chapter" : "All chapters",
      SECTIONS: await Bun.file(`web/${path}/index.html`).text(),
    };
    await Bun.write(
      `dist/${path}/index.html`,
      layout.replace(/%([A-Z_]+)%/g, (_, name) => values[name]),
    );
  }
}

if (import.meta.main) {
  await rm("dist", { recursive: true, force: true });
  await Bun.build({
    entrypoints: ["index", ...CHAPTERS.map(({ path }) => `${path}/index`)].map(
      (page) => `web/${page}.ts`,
    ),
    root: "web",
    outdir: "dist",
    format: "iife",
    minify: true,
  });
  await writeChapters();
  for (const name of ["index.html", "theme.css"])
    await cp(`web/${name}`, `dist/${name}`);
  await Bun.write(
    "dist/mistral/vocabulary.json",
    JSON.stringify(await fetchVocabulary()),
  );
  await Bun.write("dist/mistral/LICENSE.md", await download("LICENSE.md"));
}
