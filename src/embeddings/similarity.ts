export interface PackedRows {
  pieces: string[];
  rows: string;
}

export interface Neighbor {
  piece: string;
  score: number;
}

export type Rows = Map<string, Int16Array>;

/** Unpacks rows of equal length, one per piece, from base64. */
export function unpack({ pieces, rows }: PackedRows): Rows {
  const bytes = Uint8Array.from(atob(rows), (char) => char.charCodeAt(0));
  const numbers = new Int16Array(bytes.buffer);
  const width = numbers.length / pieces.length;
  return new Map(
    pieces.map((piece, i) => [
      piece,
      numbers.subarray(i * width, (i + 1) * width),
    ]),
  );
}

function dot(a: Int16Array, b: Int16Array): number {
  return a.reduce((sum, x, i) => sum + x * b[i], 0);
}

/** Scores how alike two rows are: 1 is the same direction, 0 is unrelated. */
export function similarity(a: Int16Array, b: Int16Array): number {
  return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
}

/** Lists the pieces whose rows are most like this one's, closest first. */
export function nearest(piece: string, rows: Rows, count: number): Neighbor[] {
  const row = rows.get(piece);
  if (!row) throw new Error(`no row for ${piece}`);
  return [...rows]
    .filter(([other]) => other !== piece)
    .map(([other, its]) => ({ piece: other, score: similarity(row, its) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, count);
}
