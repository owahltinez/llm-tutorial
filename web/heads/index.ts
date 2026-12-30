import recorded from "../../src/heads/heads.json";
import { startChapter } from "../chapter";

type Example = keyof typeof recorded.examples;

const { width, listLength, toAnimal, toStart } = recorded;
const layers = toAnimal.length;
const heads = toAnimal[0].length;
const total = layers * heads;
const count = (shares: number[][], least: number) =>
  shares.flat().filter((share) => share >= least).length;
const color = (share: number) => `bg-accent/${Math.round(share * 6) * 10}`;

startChapter({
  layers,
  heads,
  width,
  listLength,
  total,
  joined: heads * listLength,
  commas: (value: number) => value.toLocaleString("en"),
  target: "animal" as "animal" | "start",
  // One row per head and one column per layer.
  squares(target: "animal" | "start") {
    const shares = target === "animal" ? toAnimal : toStart;
    return Array.from({ length: total }, (_, i) =>
      color(shares[i % layers][Math.floor(i / layers)]),
    );
  },
  half(target: "animal" | "start") {
    return count(target === "animal" ? toAnimal : toStart, 0.5);
  },
  askers: { previous: 4, repeated: 8, next: 7, wide: 13 } as Record<
    Example,
    number
  >,
  pick(example: Example, asker: number) {
    this.askers = { ...this.askers, [example]: asker };
  },
  look(example: Example, asker: number) {
    const { tokens, shares } = recorded.examples[example];
    return tokens.map((token, i) => {
      const share = shares[asker][i];
      const hidden = i > asker;
      return {
        place: i,
        text: i === 0 ? "start" : token.trim(),
        color: hidden ? "text-soft" : color(share),
        percent: hidden
          ? "–"
          : share < 0.005
            ? "<1%"
            : `${Math.round(share * 100)}%`,
      };
    });
  },
});
