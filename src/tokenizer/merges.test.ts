import { expect, test } from "bun:test";
import { mergeOnce, splitBytes, tokenText } from "./merges";

test("each merge picks the pair with the lowest number and reports it", () => {
  const ids = new Map([
    ["er", 1258],
    ["lo", 1300],
  ]);
  expect(mergeOnce(["l", "o", "w", "e", "r"], ids)).toEqual({
    left: "e",
    right: "r",
    id: 1258,
    pieces: ["l", "o", "w", "er"],
  });
});

test("glues every place the pair appears, without overlaps", () => {
  const ids = new Map([["aa", 1256]]);
  expect(mergeOnce([..."aaabaa"], ids)?.pieces).toEqual(["aa", "a", "b", "aa"]);
});

test("stops when no pair is on the list", () => {
  expect(mergeOnce(["a", "b"], new Map())).toBeNull();
});

test("shows spaces, and the raw bytes of a split character", () => {
  expect(tokenText("Ġcat")).toBe(" cat");
  expect(tokenText(splitBytes("é")[0])).toBe("<C3>");
  expect(tokenText(splitBytes(" é").slice(0, 2).join(""))).toBe(" <C3>");
});

test("shows characters that would be invisible as bytes", () => {
  expect(tokenText(splitBytes("\u200d").join(""))).toBe("<E2808D>");
  expect(tokenText(splitBytes("\ufe0f").join(""))).toBe("<EFB88F>");
  expect(tokenText(splitBytes("❤️").join(""))).toBe("❤️");
});
