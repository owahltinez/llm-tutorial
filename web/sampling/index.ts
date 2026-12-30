import {
  chancesFor,
  countToReach,
  topChances,
} from "../../src/sampling/chances";
import runs from "../../src/sampling/runs.json";
import recorded from "../../src/sampling/scores.json";
import { startChapter } from "../chapter";

const SHOWN = 5;
const LOOP_STEPS = 20;

const { words, prompt } = recorded;
const scores = recorded.counts as [number, number][];
const tokenCount = scores.reduce((sum, [, count]) => sum + count, 0);
const normal = chancesFor(scores, 1);

const visible = (word: string) =>
  word.replaceAll(" ", "␣").replaceAll("\n", "⏎");
const percent = (chance: number) =>
  chance > 0 && chance < 0.001
    ? "under 0.1%"
    : `${(chance * 100).toFixed(chance < 0.1 || chance > 0.98 ? 1 : 0)}%`;
const greedyText = (from: number, to: number) =>
  runs.greedy
    .slice(from, to)
    .map(({ word }) => word)
    .join("");

startChapter({
  prompt,
  tokenCount,
  lowest: scores.at(-1)?.[0] ?? 0,
  best: scores
    .slice(0, SHOWN)
    .flatMap(([score, count]) => Array(count).fill(score))
    .slice(0, SHOWN)
    .map((score, i) => ({ word: words[i], score })),
  written: 0,
  loopSteps: LOOP_STEPS,
  picks: [] as string[],
  temperature: "1",
  topP: 0.9,
  samples: runs.samples,
  sample: 0,
  greedyText,
  visible,
  percent,
  number: (n: number) => n.toLocaleString("en"),
  candidates: (step: number) => runs.greedy[step].top,
  bars(temperature: string) {
    const top = topChances(chancesFor(scores, Number(temperature)), SHOWN);
    return [
      ...top.map((chance, i) => ({ label: visible(words[i]), chance })),
      {
        label: "all others",
        chance: Math.max(1 - top.reduce((a, b) => a + b), 0),
      },
    ];
  },
  addWord() {
    this.written = this.written < LOOP_STEPS ? this.written + 1 : 0;
  },
  pick() {
    // Only the likeliest words are stored, so a rarer one is drawn again.
    let word: string | undefined;
    while (!word) word = words[countToReach(normal, Math.random()) - 1];
    this.picks = [...this.picks, word];
  },
  lastPick(picks: string[]) {
    const word = picks.at(-1) ?? " …";
    return word.trim() ? word : ` ${visible(word)}`;
  },
  favoriteCount: (picks: string[]) =>
    picks.filter((word) => word === words[0]).length,
  kept(topP: number) {
    const count = countToReach(normal, topP);
    return { count, first: words.slice(0, Math.min(count, 9)) };
  },
});
