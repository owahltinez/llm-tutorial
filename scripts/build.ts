import { cp, exists, mkdir, rm } from "node:fs/promises";

const TOKENIZER =
  "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/resolve/d07744a1b69c36ce86636d90ac03c7ca710d40d4";
const CACHE = ".cache/mistral";
const PAGES = ["index", "tokenizer/index"];

export async function fetchTokenizer(): Promise<string> {
  await mkdir(CACHE, { recursive: true });
  for (const name of ["tokenizer.json", "tokenizer_config.json"]) {
    if (await exists(`${CACHE}/${name}`)) continue;
    const response = await fetch(`${TOKENIZER}/${name}`);
    if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
    await Bun.write(`${CACHE}/${name}`, response);
  }
  return CACHE;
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
  await cp(await fetchTokenizer(), "dist/mistral", { recursive: true });
}
