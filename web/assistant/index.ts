import before from "../../src/assistant/base.json";
import after from "../../src/assistant/chat.json";
import { startChapter } from "../chapter";

const LABELS = ["Australia", "Boiling an egg", "Dinner"];
const END = "<turn|>";

// Drops the formatting marks, which a chat app would turn into styling.
const plain = (text: string) =>
  text
    .replace(END, "")
    .replace(/\*\*|\$|^#+ /gm, "")
    .replace(/\*(\S+?)\*/g, "$1")
    .replaceAll("\\times", "×");

const [thought, answer] = after.thinking.example.split("<channel|>");
const [title, ...lines] = plain(thought.split("\n\n")[0])
  .replace("<|channel>", "")
  .split("\n");

startChapter({
  picked: 0,
  preferred: null as number | null,
  questions: before.questions.map(({ question, plain, chat, guesses }, i) => ({
    label: LABELS[i],
    question,
    base: plain,
    baseWithTags: chat,
    baseGuesses: guesses,
    assistant: after.questions[i].chat,
    assistantGuesses: after.questions[i].guesses,
  })),
  chat: after.prompt
    .trimEnd()
    .split("\n")
    .map((line) =>
      line
        .split(/(<[^>]+>)/)
        .filter(Boolean)
        .map((text) => ({ text, special: text.startsWith("<") })),
    ),
  preference: {
    question: after.preference.question,
    answers: after.preference.answers.map(plain),
  },
  easy: after.easy,
  ways: [
    { label: "Straight to the answer", ...after.atOnce },
    { label: "Notes first", ...after.thinking },
  ].map(({ label, answers, right }) => ({
    label,
    right: answers.filter((answer) => answer === right).length,
    tries: answers.length,
  })),
  thinking: {
    open: "<|channel>",
    title,
    lines,
    close: "<channel|>",
    answer: plain(answer),
  },
  percent: (n: number) => (n < 0.01 ? "<1%" : `${Math.round(n * 100)}%`),
  // A finished answer has its end tag. The others were cut off.
  shorten: (text: string) => plain(text) + (text.endsWith(END) ? "" : "…"),
});
