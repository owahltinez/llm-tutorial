import { initMancha } from "mancha/browser";
import comparison from "../../src/tokenizer/comparison.json";
import {
  encode,
  numberPieces,
  type Vocabulary,
} from "../../src/tokenizer/encoder";
import {
  type Merge,
  mergeOnce,
  splitBytes,
  tokenText,
} from "../../src/tokenizer/merges";

interface Token {
  text: string;
  id: number;
}

const STEPS = 9;
// Matches duration-150 in the page.
const FADE_MS = 150;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const visible = (piece: string) =>
  tokenText(piece).replaceAll(" ", "␣").replaceAll("\n", "⏎");
const hashStep = () =>
  Math.min(Math.max(Number(location.hash.slice(1)) || 1, 1), STEPS);

let vocabulary: Vocabulary | undefined;
let ids = new Map<string, number>();

const state = {
  step: hashStep(),
  shown: hashStep(),
  fading: false,
  steps: Array.from({ length: STEPS }, (_, i) => i + 1),
  ready: false,
  failed: false,
  text: "Hello! Tokenizers are surprisingly fun.",
  word: "strawberry",
  pieces: splitBytes("strawberry"),
  last: null as Merge | null,
  finished: false,
  sentence: "The cat ate my ratatouille",
  spellings: ["cat", " cat", "Cat", " Cat", "CAT"],
  comparison,
  visible,
  number: (n: number) => n.toLocaleString("en"),
  goTo(step: number) {
    location.hash = String(step);
  },
  // `ready` is a parameter so that templates update once the tokenizer loads.
  tokens(text: string, ready: boolean): Token[] {
    if (!ready || !vocabulary) return [];
    return encode(text, vocabulary.pattern, ids).map(({ piece, id }) => ({
      id,
      text: visible(piece),
    }));
  },
  // The first 1,256 numbers are special tokens and single bytes.
  listed(numbers: number[], ready: boolean) {
    if (!ready || !vocabulary) return [];
    const { pieces, firstId } = vocabulary;
    return numbers.map((id) => ({
      order: id - 1255,
      text: visible(pieces[id - firstId]),
    }));
  },
  startWord(word: string) {
    $.word = word;
    $.pieces = splitBytes(word);
    $.last = null;
    $.finished = false;
  },
  merge() {
    const next = mergeOnce($.pieces, ids);
    if (next) {
      $.last = next;
      $.pieces = next.pieces;
    }
    $.finished = !mergeOnce(next?.pieces ?? $.pieces, ids);
  },
};

let $: typeof state = state;

async function loadTokenizer() {
  try {
    const response = await fetch("../mistral/vocabulary.json");
    if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
    const loaded: Vocabulary = await response.json();
    vocabulary = loaded;
    ids = numberPieces(loaded);
    $.ready = true;
  } catch (error) {
    console.error("tokenizer failed to load", { error });
    $.failed = true;
  }
}

initMancha({
  target: "body",
  css: ["utils"],
  state,
  // The page stays hidden until this resolves, so the download starts after.
  callback: async (renderer) => {
    $ = renderer.$ as unknown as typeof state;
    await renderer.mount(document.body);
    window.addEventListener("hashchange", async () => {
      $.step = hashStep();
      if (!reducedMotion.matches) {
        $.fading = true;
        await new Promise((done) => setTimeout(done, FADE_MS));
      }
      $.shown = $.step;
      $.fading = false;
      scrollTo(0, 0);
    });
    window.addEventListener("keydown", (event) => {
      if (event.target instanceof HTMLInputElement) return;
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key] ?? 0;
      const step = $.step + move;
      if (move && step >= 1 && step <= STEPS) $.goTo(step);
    });
  },
}).then(loadTokenizer);
