import { mergeOnce, splitBytes } from "./merges";

/** The parts of a tokenizer file that encoding needs. */
export interface Vocabulary {
  pattern: string;
  firstId: number;
  pieces: string[];
}

export interface Token {
  piece: string;
  id: number;
}

/** Numbers every piece by its position in the list. */
export function numberPieces(vocabulary: Vocabulary): Map<string, number> {
  const { pieces, firstId } = vocabulary;
  return new Map(pieces.map((piece, i) => [piece, firstId + i]));
}

/** Splits text into words, then glues each word's bytes until nothing fits. */
export function encode(
  text: string,
  pattern: string,
  ids: Map<string, number>,
): Token[] {
  const words = text.match(new RegExp(pattern, "gu")) ?? [];
  return words.flatMap((word) => {
    let pieces = splitBytes(word);
    for (let next = mergeOnce(pieces, ids); next; ) {
      pieces = next.pieces;
      next = mergeOnce(pieces, ids);
    }
    return pieces.map((piece) => ({ piece, id: ids.get(piece) ?? 0 }));
  });
}
