import { expect, test } from "bun:test";
import recorded from "./nearest.json";
import packed from "./rows.json";
import { nearest, similarity, unpack } from "./similarity";

test("scores direction and ignores size", () => {
  const row = new Int16Array([1, 2, 0]);
  expect(similarity(row, new Int16Array([2, 4, 0]))).toBeCloseTo(1);
  expect(similarity(row, new Int16Array([0, 0, 5]))).toBe(0);
  expect(similarity(row, new Int16Array([-1, -2, 0]))).toBeCloseTo(-1);
});

test("the shortened rows give the same neighbors as the full table", () => {
  const rows = unpack(packed.near);
  for (const [word, expected] of Object.entries(recorded)) {
    const found = nearest(`Ġ${word}`, rows, expected.length);
    expect(found.map(({ piece }) => piece)).toEqual(
      expected.map(({ piece }) => piece),
    );
    for (const [i, { score }] of expected.entries())
      expect(found[i].score).toBeCloseTo(score, 3);
  }
});

test("the full rows agree with the shortened ones", () => {
  const compared = unpack(packed.compared);
  expect(compared.get("Ġcat")?.length).toBe(3072);
  expect(
    similarity(
      compared.get("Ġcat") as Int16Array,
      compared.get("ĠCat") as Int16Array,
    ),
  ).toBeCloseTo(0.74, 2);
});
