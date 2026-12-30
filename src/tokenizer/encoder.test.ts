import { expect, test } from "bun:test";
import { encode, numberPieces, type Vocabulary } from "./encoder";
import recorded from "./mistral-ids.json";

const vocabulary: Vocabulary = await Bun.file(
  "src/tokenizer/mistral/vocabulary.json",
).json();
const ids = numberPieces(vocabulary);

test.each(recorded)("agrees with Mistral's own library on %p", (sample) => {
  const tokens = encode(sample.text, vocabulary.pattern, ids);
  expect(tokens.map(({ id }) => id)).toEqual(sample.ids);
});
