import packed from "../../src/embeddings/rows.json";
import { nearest, similarity, unpack } from "../../src/embeddings/similarity";
import { startChapter } from "../chapter";

const near = unpack(packed.near);
const full = unpack(packed.compared);

const visible = (piece: string) => piece.replaceAll(" ", "␣");
const fullRow = (word: string) => full.get(` ${word}`) ?? new Int16Array();

startChapter({
  around: packed.around,
  shared: packed.shared,
  picked: { compared: "Cat", related: "Monday" } as Record<string, string>,
  visible,
  number: (n: number) => n.toLocaleString("en"),
  decimal: (n: number) => n.toFixed(2),
  nearest: (word: string, count: number) => nearest(` ${word}`, near, count),
  score: (word: string) => similarity(fullRow("cat"), fullRow(word)),
  // One zero-length line per dot, visible through its round ends.
  dots(word: string) {
    const other = fullRow(word);
    return [...fullRow("cat")]
      .map((x, i) => `M${x >> 8} ${-other[i] >> 8}h0`)
      .join("");
  },
});
