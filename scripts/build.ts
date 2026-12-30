import { cp, rm } from "node:fs/promises";
import { CHAPTERS } from "../web/chapters";

/** Writes a page with its script and styles inside, so they can't mismatch. */
async function writePage(path: string, html: string) {
  const script = await Bun.file(`dist/${path}index.js`).text();
  const styles = await Bun.file("web/theme.css").text();
  await Bun.write(
    `dist/${path}index.html`,
    html
      .replace(/<link rel="stylesheet".*?>/, () => `<style>${styles}</style>`)
      .replace(
        '<script src="index.js"></script>',
        () => `<script>${script.replaceAll("</script", "<\\/script")}</script>`,
      ),
  );
  await rm(`dist/${path}index.js`);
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
    await writePage(
      `${path}/`,
      layout.replace(/%([A-Z_]+)%/g, (_, name) => values[name]),
    );
  }
}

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
await writePage("", await Bun.file("web/index.html").text());
await cp("src/tokenizer/mistral", "dist/mistral", { recursive: true });
