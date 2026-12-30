import { expect, test } from "bun:test";
import recorded from "./cache.json";
import { cacheBytes, everythingBytes } from "./cost";

test("matches the size of the model's own cache", () => {
  for (const { tokens, cacheBytes: measured } of recorded.timings)
    expect(cacheBytes(recorded.shape, tokens)).toBe(measured);
});

test("counts every head in every layer when nothing is shared", () => {
  const layers = [
    { keeps: "all", numbers: 4 },
    { keeps: "none", numbers: 2 },
  ];
  expect(everythingBytes({ layers, heads: 3, window: 8 }, 10)).toBe(720);
});

test("the earlier token's keys and values stayed exactly the same", () => {
  expect(recorded.largestDifference).toBe(0);
});
