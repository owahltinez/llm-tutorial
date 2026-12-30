import checkpoints from "../../src/training/checkpoints.json";
import { COUNTRIES } from "../../src/training/countries";
import { LetterModel } from "../../src/training/letters";
import { startChapter } from "../chapter";

const ROUNDS = 4000;
const LESSONS_PER_ROUND = 32;
const RATE = 0.5;
const SAVE_AT = [0, 100, 1000, ROUNDS];
// Training pauses this often so the page can still draw and scroll.
const BURST_MS = 10;

let letters = new LetterModel(COUNTRIES);
const lessons = letters.lessons(COUNTRIES);
const nudged = new LetterModel(COUNTRIES);
const nudgeLesson = nudged.lessons(["Franc"]).slice(4, 5);

const pause = () => new Promise((done) => setTimeout(done));

const randomLessons = () =>
  Array.from(
    { length: LESSONS_PER_ROUND },
    () => lessons[Math.floor(Math.random() * lessons.length)],
  );

function writeName() {
  const name = letters.write();
  return COUNTRIES.includes(name) ? `${name} ✓` : name || "(nothing)";
}

startChapter({
  untrained: checkpoints[0].outputs[0],
  graded: checkpoints[checkpoints.length - 1].lesson,
  taught: checkpoints[checkpoints.length - 1].outputs[0].next,
  chance: 20,
  nudges: 0,
  running: false,
  round: 0,
  loss: letters.measure(lessons).loss,
  line: "",
  saved: [] as { round: number; names: string }[],
  checkpoint: 0,
  checkpoints,
  countries: COUNTRIES.length,
  weights: nudged.weights.length,
  rounds: ROUNDS,
  lessonsPerRound: LESSONS_PER_ROUND,
  number: (n: number) => n.toLocaleString("en"),
  percent: (n: number) => (n < 0.01 ? "<1%" : `${Math.round(n * 100)}%`),
  amount: (tokens: number) =>
    tokens
      ? `${Number((tokens / 1e9).toPrecision(3))} billion tokens`
      : "nothing yet",
  surprise: (percent: number) => Math.abs(Math.log(percent / 100)),
  curve: Array.from(
    { length: 100 },
    (_, i) =>
      `${i ? "L" : "M"}${3 * i + 3} ${120 + 24 * Math.log((i + 1) / 100)}`,
  ).join(""),
  // `nudges` is a parameter so that templates update after each nudge.
  nudgedChance: (_nudges: number) =>
    Math.exp(-nudged.measure(nudgeLesson).loss),
  nudge() {
    nudged.step(nudgeLesson, RATE);
    this.nudges++;
  },
  async train() {
    letters = new LetterModel(COUNTRIES);
    this.running = true;
    this.round = 0;
    this.loss = letters.measure(lessons).loss;
    this.line = `M0 ${100 - this.loss * 25}`;
    this.saved = [];
    for (const target of SAVE_AT) {
      while (this.round < target) {
        const stop = performance.now() + BURST_MS;
        let total = 0;
        let count = 0;
        do {
          total += letters.step(randomLessons(), RATE);
          count++;
        } while (this.round + count < target && performance.now() < stop);
        this.round += count;
        this.loss = total / count;
        this.line += `L${(this.round / ROUNDS) * 300} ${100 - this.loss * 25}`;
        await pause();
      }
      const names = Array.from({ length: 4 }, writeName).join(", ");
      this.saved = [...this.saved, { round: target, names }];
    }
    this.running = false;
  },
});
