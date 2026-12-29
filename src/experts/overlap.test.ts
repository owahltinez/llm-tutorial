import { expect, test } from "bun:test";
import { averageShared, sharedCount, type Token } from "./overlap";

const token = (text: string, sentence: number, experts: number[]): Token => ({
  text,
  sentence,
  experts,
  shares: [],
});

test("counts experts picked by both tokens, in any order", () => {
  const a = token(" cat", 0, [1, 2, 3]);
  expect(sharedCount(a, token(" dog", 1, [3, 9, 1]))).toBe(2);
  expect(sharedCount(a, token(" dog", 1, [7, 8, 9]))).toBe(0);
});

test("averages over the matching pairs, counting each pair once", () => {
  const tokens = [
    token(" the", 0, [1, 2]),
    token(" the", 1, [1, 2]),
    token(" pan", 1, [2, 3]),
  ];
  const sameWord = (a: Token, b: Token) => a.text === b.text;
  expect(averageShared(tokens, sameWord)).toBe(2);
  expect(averageShared(tokens, (a, b) => !sameWord(a, b))).toBe(1);
});
