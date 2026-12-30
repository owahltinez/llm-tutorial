import recorded from "../../src/blocks/recorded.json";
import { startChapter } from "../chapter";

const { after, answer, without, scales, shown, sizes, width } = recorded;
const { before, attention, mlp, extra } = shown.rows;
const parts = [before, attention, mlp, extra];
const largest = Math.max(...sizes);
const smallest = Math.min(...sizes);

startChapter({
  after,
  answer,
  without,
  sizes,
  width,
  blocks: after.length,
  shownBlock: shown.block,
  scales: { least: Math.min(...scales), most: Math.max(...scales) },
  largest,
  smallest,
  sums: [
    { name: "Coming in", numbers: before },
    { name: "Attention", numbers: attention },
    { name: "MLP", numbers: mlp },
    { name: "Extra input", numbers: extra },
    {
      name: "New total",
      numbers: before.map((_, i) =>
        parts.reduce((sum, row) => sum + row[i], 0),
      ),
    },
  ],
  stillRight: without.filter(([best]) => best.text === " Au").length,
  peeked: "1",
  removed: "10",
  visible: (text: string) => text.replaceAll(" ", "␣").replaceAll("\n", "⏎"),
  number: (n: number) => n.toLocaleString("en"),
  decimal: (n: number) => n.toFixed(2).replace("-", "−"),
  percent: (n: number) => `${n.toFixed(1)}%`,
});
