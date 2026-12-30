import recorded from "../../src/cache/cache.json";
import { cacheBytes, everythingBytes } from "../../src/cache/cost";
import { startChapter } from "../chapter";

const { shape, saved, timings, bookTokens } = recorded;
const MAX_ROWS = 10;

const texts = [
  { name: "A chat", tokens: 2000 },
  { name: "Alice in Wonderland", tokens: bookTokens },
  { name: "The most it can read", tokens: shape.maxTokens },
];

startChapter({
  shape,
  saved,
  timings,
  texts,
  text: 2,
  rows: 3,
  maxRows: MAX_ROWS,
  number: (n: number) => n.toLocaleString("en"),
  // What has been read after `count` tokens when nothing is kept.
  readAgain: (count: number) => (count * (count + 1)) / 2,
  upTo: (count: number) => Array.from({ length: count }, (_, i) => i + 1),
  duration: (ms: number) =>
    ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`,
  size: (bytes: number) =>
    bytes < 1e9
      ? `${Math.round(bytes / 1e6)} MB`
      : `${(bytes / 1e9).toFixed(1)} GB`,
  layersKeeping: (what: string) =>
    shape.layers.filter(({ keeps }) => keeps === what).length,
  everything: (tokens: number) => everythingBytes(shape, tokens),
  caches(text: number) {
    const { tokens } = texts[text];
    const longest = everythingBytes(shape, shape.maxTokens);
    return [
      { name: "Keeping everything", bytes: everythingBytes(shape, tokens) },
      { name: "Gemma's cache", bytes: cacheBytes(shape, tokens) },
    ].map((cache) => ({ ...cache, share: cache.bytes / longest }));
  },
  addToken() {
    this.rows = this.rows < MAX_ROWS ? this.rows + 1 : 1;
  },
});
