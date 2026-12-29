import { expect, test } from "bun:test";
import { chancesFor, countToReach, topChances } from "./chances";
import expected from "./expected.json";
import recorded from "./scores.json";

const scores = recorded.counts as [number, number][];

test("covers the model's whole list of tokens", () => {
  expect(scores.reduce((sum, [, count]) => sum + count, 0)).toBe(131_072);
});

for (const { temperature, top, rest, kept } of expected) {
  test(`matches the recorded chances at temperature ${temperature}`, () => {
    const chances = chancesFor(scores, temperature);
    const shown = topChances(chances, 8);
    for (const [i, chance] of shown.entries())
      expect(chance).toBeCloseTo(top[i], 9);
    expect(1 - shown.reduce((a, b) => a + b)).toBeCloseTo(rest, 9);
    for (const [target, count] of Object.entries(kept))
      expect(countToReach(chances, Number(target))).toBe(count);
  });
}

test("picks each token as often as its chance says", () => {
  const chances = [
    { chance: 0.5, count: 1 },
    { chance: 0.25, count: 2 },
  ];
  expect(
    [0, 0.49, 0.5, 0.74, 0.75, 0.99].map(
      (roll) => countToReach(chances, roll) - 1,
    ),
  ).toEqual([0, 0, 0, 1, 1, 2]);
});
