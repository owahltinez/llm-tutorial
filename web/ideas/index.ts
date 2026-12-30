import recorded from "../../src/ideas/recorded.json";
import { startChapter } from "../chapter";
import { CHAPTERS } from "../chapters";

const { words, sums, memory, mistralLooksBack } = recorded;

const stop = (text: string, ...paths: string[]) => ({
  text,
  chapters: CHAPTERS.filter(({ path }) => paths.includes(path)),
});

startChapter({
  path: [
    stop(
      "Text becomes tokens, and each one picks a row of numbers.",
      "tokenizer",
      "embeddings",
    ),
    stop(
      "In every block, a token takes in what it needs from earlier ones.",
      "attention",
      "heads",
      "mask",
    ),
    stop("Then the block works on each token alone.", "mlp", "experts"),
    stop("After the last block, one token is chosen.", "blocks", "sampling"),
    stop("It joins the text, and it all starts again.", "cache"),
    stop("Training set all the weights.", "training", "assistant"),
  ],
  words,
  sums,
  memory,
  mistralLooksBack,
  lookBackCount: mistralLooksBack.filter(Boolean).length,
  loop: 0,
  // The text length is 2 to this power, so the slider covers short and long.
  power: 14,
  tokens: (power: number) => 2 ** power,
  number: (n: number) => n.toLocaleString("en"),
  percent: (share: number) => `${Math.round(share * 100)}%`,
  megabytes: (bytes: number) =>
    `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`,
});
