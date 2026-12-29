import recorded from "../../src/cache/cache.json";
import { bytesPerToken } from "../../src/cache/cost";
import { startChapter } from "../chapter";

const { shape, saved, timings, bookTokens, modelBytes, gemmaLayers } = recorded;
const perToken = bytesPerToken(shape);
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
  modelBytes,
  gemmaLayers,
  perToken,
  texts,
  text: 0,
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
    gemmaLayers.filter((kept) => kept === what).length,
  addToken() {
    this.rows = this.rows < MAX_ROWS ? this.rows + 1 : 1;
  },
});
