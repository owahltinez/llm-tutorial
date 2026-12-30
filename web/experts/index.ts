import {
  averageShared,
  sharedCount,
  type Token,
} from "../../src/experts/overlap";
import routing from "../../src/experts/routing.json";
import { startChapter } from "../chapter";

const COOKING = [4, 5];
const isCooking = (token: Token) => COOKING.includes(token.sentence);

const tokensIn = (block: number): Token[] => {
  const pick = routing.picks.find((pick) => pick.block === block);
  if (!pick) throw new Error(`no experts recorded for block ${block}`);
  return pick.sentences.flatMap(({ experts, shares }, sentence) =>
    // The first token only marks the start of the text.
    routing.sentences[sentence].slice(1).map((text, i) => ({
      text,
      sentence,
      experts: experts[i + 1],
      shares: shares[i + 1],
    })),
  );
};

// Blocks count from 0 in the recording and from 1 on the page.
const early = tokensIn(3);
const late = tokensIn(10);

const dots = (places: number[], columns: number) =>
  places.map((at) => `M${at % columns} ${Math.floor(at / columns)}h0`).join("");
const upTo = (count: number) => [...Array(count).keys()];

// Skips the token that marks the start, like the other screens.
const usedByPrompt = routing.picks.flatMap(({ sentences }, block) =>
  [...new Set(sentences[0].experts.slice(1).flat())].map(
    (expert) => block * routing.experts + expert,
  ),
);

const average = (tokens: Token[], matches: (a: Token, b: Token) => boolean) =>
  averageShared(tokens, matches).toFixed(1);

const butter = early.findIndex((token) => token.text === " butter");

const differs = (a: Token, b: Token) => a.text !== b.text;
const bySentence = (tokens: Token[]) =>
  routing.sentences.map((_, i) => tokens.filter((t) => t.sentence === i));

startChapter({
  early,
  late,
  bySentence,
  prompt: early.filter((token) => token.sentence === 0),
  asked: 3,
  compared: { early: butter, late: butter },
  sharedCount,
  allExperts: dots(upTo(routing.experts), 32),
  expertDots: (token: Token) => dots(token.experts, 32),
  everyExpert: dots(upTo(routing.experts * routing.expertBlocks), 128),
  usedExperts: dots(usedByPrompt, 128),
  usedCount: usedByPrompt.length.toLocaleString("en"),
  expertCount: (routing.experts * routing.expertBlocks).toLocaleString("en"),
  expertBlocks: routing.expertBlocks,
  percent: (share: number) =>
    share < 0.01 ? "<1%" : `${Math.round(share * 100)}%`,
  usesExpert: (token: Token, expert: number) => token.experts.includes(expert),
  countUsing: (expert: number, cooking: boolean) => {
    const group = late.filter((token) => isCooking(token) === cooking);
    const using = group.filter((token) => token.experts.includes(expert));
    return `${using.length} of the ${group.length}`;
  },
  averages: {
    earlySameWord: average(
      early,
      (a, b) => !differs(a, b) && a.sentence !== b.sentence,
    ),
    earlyDifferent: average(early, differs),
    lateCooking: average(
      late,
      (a, b) => differs(a, b) && isCooking(a) && isCooking(b),
    ),
    lateMixed: average(
      late,
      (a, b) => differs(a, b) && isCooking(a) !== isCooking(b),
    ),
  },
});
