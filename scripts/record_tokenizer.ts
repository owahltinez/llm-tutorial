import { byteChars } from "../src/tokenizer/merges";

const MODEL =
  "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18";
const OUT = "src/tokenizer/mistral";

async function download(name: string) {
  const response = await fetch(`${MODEL}/${name}`);
  if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
  return response;
}

const { config, vocab } = await (await download("tekken.json")).json();
const firstId: number = config.default_num_special_tokens;
const used: { token_bytes: string }[] = vocab.slice(
  0,
  config.default_vocab_size - firstId,
);
// Keeps only what the page needs from Mistral's 33 MB file.
const vocabulary = {
  pattern: config.pattern,
  firstId,
  pieces: used.map(({ token_bytes }) =>
    byteChars(Buffer.from(token_bytes, "base64")).join(""),
  ),
};
await Bun.write(`${OUT}/vocabulary.json`, JSON.stringify(vocabulary));
await Bun.write(`${OUT}/LICENSE.txt`, await download("LICENSE.md"));
