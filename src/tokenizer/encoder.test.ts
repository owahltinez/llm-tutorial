import { expect, test } from "bun:test";
import { fetchVocabulary } from "../../scripts/build";
import { encode, numberPieces } from "./encoder";
import recorded from "./mistral-ids.json";

const vocabulary = await fetchVocabulary();
const ids = numberPieces(vocabulary);

test.each(recorded)("agrees with Mistral's own library on %p", (sample) => {
  const tokens = encode(sample.text, vocabulary.pattern, ids);
  expect(tokens.map(({ id }) => id)).toEqual(sample.ids);
});
