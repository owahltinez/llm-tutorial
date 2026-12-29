/** A score and how many tokens got it, listed from high to low. */
export type ScoreCount = [score: number, count: number];

/** Every token's chance, from high to low: `count` tokens share each one. */
export interface Chance {
  chance: number;
  count: number;
}

/** Softmax: turns scores into chances that add up to 1. */
export function chancesFor(
  scores: ScoreCount[],
  temperature: number,
): Chance[] {
  const best = scores[0][0];
  const weigh = (score: number) => Math.exp((score - best) / temperature);
  const total = scores.reduce(
    (sum, [score, count]) => sum + weigh(score) * count,
    0,
  );
  return scores.map(([score, count]) => ({
    chance: weigh(score) / total,
    count,
  }));
}

/** The chances of the `length` likeliest tokens, one by one. */
export function topChances(chances: Chance[], length: number): number[] {
  const top: number[] = [];
  for (const { chance, count } of chances) {
    for (let i = 0; i < count && top.length < length; i++) top.push(chance);
    if (top.length === length) break;
  }
  return top;
}

/** How many of the likeliest tokens it takes to reach `target`. */
export function countToReach(chances: Chance[], target: number): number {
  let tokens = 0;
  let sum = 0;
  for (const { chance, count } of chances) {
    if (sum + chance * count >= target)
      return tokens + Math.max(Math.ceil((target - sum) / chance), 1);
    tokens += count;
    sum += chance * count;
  }
  return tokens;
}
