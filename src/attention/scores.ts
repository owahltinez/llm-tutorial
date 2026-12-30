export const dot = (a: number[], b: number[]) =>
  a.reduce((total, number, i) => total + number * b[i], 0);

/** Turns scores into shares that add up to 1. */
export function softmax(scores: number[]): number[] {
  const top = Math.max(...scores);
  const powers = scores.map((score) => Math.exp(score - top));
  const total = powers.reduce((sum, power) => sum + power, 0);
  return powers.map((power) => power / total);
}

/** How well a query matches each key. */
export const scoreKeys = (query: number[], keys: number[][]) =>
  keys.map((key) => dot(query, key));

/** Adds up lists of numbers, each counted by its share. */
export const mix = (shares: number[], values: number[][]) =>
  values[0].map((_, i) =>
    dot(
      shares,
      values.map((value) => value[i]),
    ),
  );
