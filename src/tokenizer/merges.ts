export interface Merge {
  left: string;
  right: string;
  id: number;
  pieces: string[];
}

// Pieces hold each byte as a printable character; unprintable bytes shift past 255.
const BYTE_TO_CHAR: string[] = [];
for (let byte = 0, shifted = 256; byte < 256; byte++) {
  const printable = (byte > 32 && byte < 127) || (byte > 160 && byte !== 173);
  BYTE_TO_CHAR.push(String.fromCharCode(printable ? byte : shifted++));
}
const CHAR_TO_BYTE = new Map(BYTE_TO_CHAR.map((char, byte) => [char, byte]));

/** Writes each byte as the character that stands for it in a piece. */
export function byteChars(bytes: Uint8Array): string[] {
  return [...bytes].map((byte) => BYTE_TO_CHAR[byte]);
}

/** Splits text into single bytes, the pieces merging starts from. */
export function splitBytes(text: string): string[] {
  return byteChars(new TextEncoder().encode(text));
}

/** Turns a piece back into readable text, or hex if it is part of a character. */
export function tokenText(piece: string): string {
  if (piece[0] === BYTE_TO_CHAR[32]) return ` ${tokenText(piece.slice(1))}`;
  const bytes = [...piece].map((char) => CHAR_TO_BYTE.get(char) ?? 0);
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(
      new Uint8Array(bytes),
    );
  } catch {
    return `<${bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join("")}>`;
  }
}

/** Glues the pair whose result was learned first, or returns null if none was. */
export function mergeOnce(
  pieces: string[],
  ids: Map<string, number>,
): Merge | null {
  let best: Omit<Merge, "pieces"> | null = null;
  for (let i = 0; i + 1 < pieces.length; i++) {
    const [left, right] = [pieces[i], pieces[i + 1]];
    const id = ids.get(left + right);
    if (id && (!best || id < best.id)) best = { left, right, id };
  }
  if (!best) return null;
  const merged: string[] = [];
  for (let i = 0; i < pieces.length; i++) {
    const fits = pieces[i] === best.left && pieces[i + 1] === best.right;
    merged.push(fits ? best.left + best.right : pieces[i]);
    if (fits) i++;
  }
  return { ...best, pieces: merged };
}
