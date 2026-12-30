import recorded from "../../src/looping/recorded.json";
import { startChapter } from "../chapter";

const { questions, short, long, sums, width, states } = recorded;
const [example, answer] = recorded.chain as [string, number];
const [steps, question] = example.split(", so ");

startChapter({
  questions,
  steps: steps.split(", "),
  last: question[0],
  answer,
  letters: 6,
  chains: { 4: short, 6: long },
  sums,
  width: width.toLocaleString("en"),
  states: states
    .slice(0, 2)
    .map((numbers) => numbers.map((n) => n.toFixed(1).replace("-", "−"))),
  percent: (share: number) => `${Math.round(share * 100)}%`,
});
