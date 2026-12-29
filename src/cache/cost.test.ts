import { expect, test } from "bun:test";
import recorded from "./cache.json";
import { bytesPerToken } from "./cost";

test("matches the size of the model's own cache", () => {
  for (const { tokens, cacheBytes } of recorded.timings)
    expect(tokens * bytesPerToken(recorded.shape)).toBe(cacheBytes);
});

test("the earlier token's keys and values stayed exactly the same", () => {
  expect(recorded.largestDifference).toBe(0);
});
