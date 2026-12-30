import head from "../../src/attention/head.json";
import { mix, scoreKeys, softmax } from "../../src/attention/scores";
import { startChapter } from "../chapter";

const words = head.tokens.map((token) =>
  token === "<bos>" ? "start" : token.trim(),
);
const it = words.indexOf("it");
const animal = words.indexOf("animal");

// Adding 0 after rounding turns -0 into 0.
const signed = (value: number, digits = 2) =>
  (Number(value.toFixed(digits)) + 0).toFixed(digits).replace("-", "−");
const percent = (share: number) =>
  share < 0.005 ? "<1%" : `${Math.round(share * 100)}%`;

/** Compares a word with itself and every word before it. */
function look(asker: number) {
  const scores = scoreKeys(head.queries[asker], head.keys.slice(0, asker + 1));
  const shares = softmax(scores);
  return words.map((text, i) => ({
    place: i,
    text,
    score: i > asker ? "" : signed(scores[i], 1),
    hidden: i > asker,
    share: shares[i] ?? 0,
    percent: i > asker ? "–" : percent(shares[i]),
  }));
}

const mine = look(it).slice(0, it + 1);
const biggest = [...mine.keys()].sort((a, b) => mine[b].share - mine[a].share);
const mixed = mix(
  mine.map(({ share }) => share),
  head.values.slice(0, it + 1),
);
const firstFour = (list: number[]) =>
  list.slice(0, 4).map((value) => signed(value));

startChapter({
  words,
  look,
  mine,
  shade: ({ share, hidden }: { share: number; hidden: boolean }) =>
    hidden ? "text-soft" : `bg-accent/${Math.round(share * 6) * 10}`,
  asker: it,
  compared: animal,
  listLength: head.keys[0].length,
  animalPercent: mine[animal].percent,
  choices: ["animal", "cross", "street"].map((word) => words.indexOf(word)),
  comparison(word: number) {
    const query = head.queries[it];
    const key = head.keys[word];
    return {
      rows: [
        { name: "Query, “it”", numbers: firstFour(query) },
        { name: `Key, “${words[word]}”`, numbers: firstFour(key) },
        {
          name: "Multiplied",
          numbers: firstFour(query.map((value, i) => value * key[i])),
        },
      ],
      score: mine[word].score,
    };
  },
  parts: biggest.slice(0, 3).map((i) => ({
    text: words[i],
    percent: mine[i].percent,
    numbers: firstFour(head.values[i].map((value) => value * mine[i].share)),
  })),
  othersPercent: percent(
    biggest.slice(3).reduce((sum, i) => sum + mine[i].share, 0),
  ),
  mixed: firstFour(mixed),
});
