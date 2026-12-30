import { expect, test } from "bun:test";
import head from "./head.json";
import { mix, scoreKeys, softmax } from "./scores";

test("one more point is e times the share", () => {
  const [low, high] = softmax([-3, -2]);
  expect(low + high).toBeCloseTo(1);
  expect(high / low).toBeCloseTo(Math.E);
});

test("large scores don't overflow", () => {
  expect(softmax([1000, 1000])).toEqual([0.5, 0.5]);
});

test("mix counts each list by its share", () => {
  expect(
    mix(
      [0.25, 0.75],
      [
        [4, 0],
        [0, 8],
      ],
    ),
  ).toEqual([1, 6]);
});

test("recorded queries and keys give the model's own shares", () => {
  head.queries.forEach((query, asker) => {
    const shares = softmax(scoreKeys(query, head.keys.slice(0, asker + 1)));
    shares.forEach((share, i) => {
      expect(Math.abs(share - head.shares[asker][i])).toBeLessThan(0.01);
    });
  });
});
