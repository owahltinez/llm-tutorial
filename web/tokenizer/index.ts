import { Tokenizer } from "@huggingface/tokenizers";
import { initMancha } from "mancha/browser";
import comparison from "../../src/tokenizer/comparison.json";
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
const visible = (piece: string) =>
  tokenText(piece).replaceAll(" ", "␣").replaceAll("\n", "⏎");
const hashStep = () =>
  Math.min(Math.max(Number(location.hash.slice(1)) || 1, 1), STEPS);

let tokenizer: Tokenizer | undefined;
let ids = new Map<string, number>();

async function loadJson(name: string) {
  const response = await fetch(`../mistral/${name}`);
  if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
  return response.json();
}

const state = {
  step: hashStep(),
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
    if (!ready || !tokenizer) return [];
    const encoded = tokenizer.encode(text, {
      add_special_tokens: false,
    });
    return encoded.ids.map((id, i) => ({
      id,
      text: visible(encoded.tokens[i]),
    }));
  },
  // Piece numbers follow the order they were learned, after 1,256 fixed ones.
  learned(numbers: number[], ready: boolean) {
    if (!ready) return [];
    return numbers.map((id) => ({
      order: id - 1255,
      text: visible(tokenizer?.id_to_token(id) ?? ""),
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
    const [json, config] = await Promise.all([
      loadJson("tokenizer.json"),
      loadJson("tokenizer_config.json"),
    ]);
    tokenizer = new Tokenizer(json, config);
    ids = tokenizer.get_vocab();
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
    window.addEventListener("hashchange", () => {
      $.step = hashStep();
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
