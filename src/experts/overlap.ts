export interface Token {
  text: string;
  sentence: number;
  experts: number[];
  shares: number[];
}

/** How many experts two tokens have in common. */
export const sharedCount = (a: Token, b: Token) =>
  a.experts.filter((expert) => b.experts.includes(expert)).length;

/** The average of `sharedCount` over every pair that `matches` accepts. */
export function averageShared(
  tokens: Token[],
  matches: (a: Token, b: Token) => boolean,
) {
  const counts = tokens.flatMap((a, i) =>
    tokens
      .slice(i + 1)
      .filter((b) => matches(a, b))
      .map((b) => sharedCount(a, b)),
  );
  return counts.reduce((sum, count) => sum + count, 0) / counts.length;
}
