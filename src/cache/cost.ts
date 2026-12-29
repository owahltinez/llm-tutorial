export interface Shape {
  layers: number;
  heads: number;
  numbers: number;
}

const LISTS = 2; // A key and a value.
const BYTES_PER_NUMBER = 2;

/** Memory that a cache needs for every token of text. */
export function bytesPerToken({ layers, heads, numbers }: Shape): number {
  return layers * heads * numbers * LISTS * BYTES_PER_NUMBER;
}
