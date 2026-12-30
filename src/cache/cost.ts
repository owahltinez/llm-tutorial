export interface Shape {
  layers: { keeps: string; numbers: number }[];
  heads: number;
  window: number;
}

const LISTS = 2; // A key and a value.
const BYTES_PER_NUMBER = 2;

/** Memory if every head in every layer kept every token. */
export function everythingBytes({ layers, heads }: Shape, tokens: number) {
  const numbers = layers.reduce((sum, layer) => sum + layer.numbers, 0);
  return tokens * heads * numbers * LISTS * BYTES_PER_NUMBER;
}

/** Memory for one shared set per layer, in the layers that keep any. */
export function cacheBytes({ layers, window }: Shape, tokens: number) {
  const kept: Record<string, number> = {
    all: tokens,
    // The next token is the last one in the window, so it isn't stored yet.
    recent: Math.min(tokens, window - 1),
    none: 0,
  };
  return layers.reduce(
    (sum, { keeps, numbers }) =>
      sum + kept[keeps] * numbers * LISTS * BYTES_PER_NUMBER,
    0,
  );
}
