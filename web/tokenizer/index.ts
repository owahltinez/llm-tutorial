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
import { startChapter } from "../chapter";

interface Token {
  text: string;
  id: number;
}

const visible = (piece: string) =>
  tokenText(piece).replaceAll(" ", "␣").replaceAll("\n", "⏎");

let vocabulary: Vocabulary | undefined;
let ids = new Map<string, number>();

async function loadTokenizer() {
  const response = await fetch("../mistral/vocabulary.json", {
    cache: "no-cache",
  });
  if (!response.ok) throw new Error(`${response.status} for ${response.url}`);
  const loaded: Vocabulary = await response.json();
  vocabulary = loaded;
  ids = numberPieces(loaded);
}

startChapter(
  {
    text: "Hello! Tokenizers are fun 🍓",
    word: "strawberry",
    pieces: splitBytes("strawberry"),
    last: null as Merge | null,
    finished: false,
    sentence: "The cat ate my ratatouille",
    spellings: ["cat", "Cat", "CAT"],
    languages: [
      { name: "Chinese", lang: "zh", text: "我喜欢猫" },
      { name: "Japanese", lang: "ja", text: "猫が好きです" },
      {
        name: "Korean, which does use spaces",
        lang: "ko",
        text: "저는 고양이를 좋아해요",
      },
    ],
    visible,
    bytes: (text: string) =>
      Array.from(new TextEncoder().encode(text), (byte) =>
        byte.toString(16).toUpperCase(),
      ),
    number: (n: number) => n.toLocaleString("en"),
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
      this.word = word;
      this.pieces = splitBytes(word);
      this.last = null;
      this.finished = false;
    },
    merge() {
      const next = mergeOnce(this.pieces, ids);
      if (next) {
        this.last = next;
        this.pieces = next.pieces;
      }
      this.finished = !mergeOnce(next?.pieces ?? this.pieces, ids);
    },
  },
  loadTokenizer,
);
