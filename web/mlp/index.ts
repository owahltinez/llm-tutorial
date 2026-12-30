import recorded from "../../src/mlp/recorded.json";
import { startChapter } from "../chapter";

type Token = (typeof recorded.firing)[number][number];

const { firing, quiet, weights } = recorded;
const total = Object.values(weights).reduce((sum, count) => sum + count);
const output = ({ gate, value }: Token) => gate * value;
const strongest = Math.max(...firing.flat().map(output));

startChapter({
  ...recorded,
  picked: 3,
  parts: [
    { name: "Lookup tables", count: weights.tables },
    { name: "MLPs", count: weights.mlp },
    { name: "Attention", count: weights.attention },
    { name: "Everything else", count: weights.rest },
  ].map(({ name, count }) => ({
    name,
    millions: Math.round(count / 1e6),
    share: (count / total) * 100,
  })),
  timesAttention: (weights.mlp / weights.attention).toFixed(1),
  output,
  shade: (token: Token) => Math.max(0, output(token) / strongest) * 100,
  number: (n: number) => n.toLocaleString("en"),
  // Rounding can leave a minus sign on zero.
  decimal: (n: number, digits: number) =>
    n
      .toFixed(digits)
      .replace(/^-(0\.0+)$/, "$1")
      .replace("-", "−"),
});
