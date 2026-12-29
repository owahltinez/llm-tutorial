import { beforeAll, expect, test } from "bun:test";
import { Tokenizer } from "@huggingface/tokenizers";
import { fetchTokenizer } from "../../scripts/build";
import { mergeOnce, splitBytes, tokenText } from "./merges";
import recorded from "./mistral-ids.json";

let tokenizer: Tokenizer;
let ids: Map<string, number>;

beforeAll(async () => {
  const dir = await fetchTokenizer();
  const json = await Bun.file(`${dir}/tokenizer.json`).json();
  const config = await Bun.file(`${dir}/tokenizer_config.json`).json();
  tokenizer = new Tokenizer(json, config);
  ids = tokenizer.get_vocab();
});

function mergeFully(pieces: string[]): string[] {
  const next = mergeOnce(pieces, ids);
  return next ? mergeFully(next.pieces) : pieces;
}

test.each([
  "strawberry",
  " strawberry",
  "antidisestablishmentarianism",
  "banana",
  "tokenizer",
  "Mississippi",
  "déjà",
  "日本語",
  "🍓",
  "a",
])("merging %p step by step gives Mistral's tokens", (word) => {
  expect(mergeFully(splitBytes(word))).toEqual(tokenizer.tokenize(word));
});

test("each merge picks the pair learned first and reports it", () => {
  expect(mergeOnce(["l", "o", "w", "e", "r"], ids)).toEqual({
    left: "e",
    right: "r",
    id: 1258,
    pieces: ["l", "o", "w", "er"],
  });
});

test("shows spaces, and the raw bytes of a split character", () => {
  expect(tokenText("Ġcat")).toBe(" cat");
  expect(tokenText(splitBytes("é")[0])).toBe("<C3>");
  expect(tokenText(splitBytes(" é").slice(0, 2).join(""))).toBe(" <C3>");
});

test.each(recorded)("agrees with Mistral's own library on %p", (sample) => {
  const options = { add_special_tokens: false };
  expect(tokenizer.encode(sample.text, options).ids).toEqual(sample.ids);
});
