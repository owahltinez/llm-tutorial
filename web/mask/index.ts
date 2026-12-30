import { softmax } from "../../src/attention/scores";
import recorded from "../../src/mask/mask.json";
import { startChapter } from "../chapter";

const { tiny, triangle, passages, order, turn } = recorded;
// Rounded first, so the angles on the page add up.
const degrees = Math.round(turn * (1800 / Math.PI)) / 10;
const label = (token: string, i: number) => (i === 0 ? "start" : token.trim());
const percent = (share: number) =>
  share < 0.005 ? "<1%" : `${Math.round(share * 100)}%`;

startChapter({
  words: triangle.tokens.map(label),
  masked: true,
  setMasked(masked: boolean) {
    this.masked = masked;
  },
  // Hidden words are left out, which equals giving them a score of -Infinity.
  triangle(masked: boolean) {
    return triangle.scores.map((scores, row) => {
      const shares = softmax(masked ? scores.slice(0, row + 1) : scores);
      return {
        text: label(triangle.tokens[row], row),
        cells: scores.map((_, i) => ({
          text: i < shares.length ? percent(shares[i]) : "",
          color:
            i < shares.length
              ? `bg-accent/${Math.round(shares[i] * 6) * 10}`
              : "bg-panel",
        })),
      };
    });
  },
  tiny,
  percent,
  // Only the letters that fit on two lines.
  excerpt: (text: string) => text.slice(0, 44),
  right: {
    masked: percent(passages.masked / passages.total),
    open: percent(passages.open / passages.total),
  },
  passages: passages.total,
  ordered: false,
  setOrdered(ordered: boolean) {
    this.ordered = ordered;
  },
  readings(ordered: boolean) {
    return order.map(({ tokens, plain, turned }) =>
      softmax(ordered ? turned : plain).map((share, i) => ({
        text: label(tokens[i], i),
        percent: percent(share),
        color: `bg-accent/${Math.round(share * 6) * 10}`,
      })),
    );
  },
  place: "4",
  angle: (place: number) => (place * degrees).toFixed(1),
});
