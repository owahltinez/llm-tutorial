import { expect, test } from "bun:test";
import { COUNTRIES } from "./countries";
import { LetterModel } from "./letters";

/** A repeatable stand-in for Math.random. */
function seeded(seed: number) {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

test("the gradient matches what nudging each weight does to the loss", () => {
  const words = ["Peru", "Mali"];
  const model = new LetterModel(words, seeded(1));
  const lessons = model.lessons(words);
  const { gradient } = model.measure(lessons);
  const size = 1e-5;
  for (let i = 0; i < model.weights.length; i++) {
    const weight = model.weights[i];
    model.weights[i] = weight + size;
    const above = model.measure(lessons).loss;
    model.weights[i] = weight - size;
    const below = model.measure(lessons).loss;
    model.weights[i] = weight;
    expect(gradient[i]).toBeCloseTo((above - below) / (2 * size), 6);
  }
});

test("each letter and the end of the word is a lesson", () => {
  const model = new LetterModel(["Chad"]);
  const [end, c, h, a, d] = [0, 1, 2, 3, 4];
  expect(model.lessons(["Chad"])).toEqual([
    { before: [end, end, end, end], next: c },
    { before: [end, end, end, c], next: h },
    { before: [end, end, c, h], next: a },
    { before: [end, c, h, a], next: d },
    { before: [c, h, a, d], next: end },
  ]);
});

test("training lowers the loss until it can write a real name", () => {
  const model = new LetterModel(["Peru"], seeded(2));
  const lessons = model.lessons(["Peru"]);
  const before = model.measure(lessons).loss;
  for (let i = 0; i < 500; i++) model.step(lessons, 0.3);
  expect(before).toBeCloseTo(Math.log(5), 1);
  expect(model.measure(lessons).loss).toBeLessThan(0.05);
  expect(model.write()).toBe("Peru");
});

test("the country list has no repeats or stray spaces", () => {
  expect(new Set(COUNTRIES).size).toBe(COUNTRIES.length);
  for (const name of COUNTRIES) expect(name).toMatch(/^[A-Z][A-Za-z ]+[a-z]$/);
});
