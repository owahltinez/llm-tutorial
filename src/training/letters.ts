const CONTEXT = 4;
const EMBEDDING = 8;
const HIDDEN = 64;
const END = "\n";

export interface Lesson {
  before: number[];
  next: number;
}

/** Guesses the next letter of a word from the four letters before it. */
export class LetterModel {
  readonly weights: Float64Array;
  private readonly letters: string[];
  private readonly offsets: number[];
  private readonly inputs = new Float64Array(CONTEXT * EMBEDDING);
  private readonly hidden = new Float64Array(HIDDEN);

  constructor(
    words: string[],
    private readonly random: () => number = Math.random,
  ) {
    this.letters = [END, ...new Set(words.join(""))];
    const count = this.letters.length;
    const width = CONTEXT * EMBEDDING;
    // Embeddings, hidden layer, its biases, output layer, its biases.
    const sizes = [
      count * EMBEDDING,
      width * HIDDEN,
      HIDDEN,
      HIDDEN * count,
      count,
    ];
    let length = 0;
    this.offsets = [];
    for (const size of sizes) {
      this.offsets.push(length);
      length += size;
    }
    this.weights = Float64Array.from({ length }, () => (random() - 0.5) * 0.2);
  }

  /** Every letter of every word is one lesson, plus where the word ends. */
  lessons(words: string[]): Lesson[] {
    return words.flatMap((word) =>
      [...word, END].map((letter, i) => ({
        before: this.context(word.slice(0, i)),
        next: this.letters.indexOf(letter),
      })),
    );
  }

  /** The chance of each letter coming next. */
  chances(before: number[]): Float64Array {
    const [embed, first, firstBias, last, lastBias] = this.offsets;
    const { weights, inputs, hidden } = this;
    for (let i = 0; i < inputs.length; i++) {
      const letter = before[Math.floor(i / EMBEDDING)];
      inputs[i] = weights[embed + letter * EMBEDDING + (i % EMBEDDING)];
    }
    for (let h = 0; h < HIDDEN; h++) {
      let sum = weights[firstBias + h];
      for (let i = 0; i < inputs.length; i++)
        sum += inputs[i] * weights[first + h * inputs.length + i];
      hidden[h] = Math.tanh(sum);
    }
    const scores = new Float64Array(this.letters.length);
    for (let c = 0; c < scores.length; c++) {
      let sum = weights[lastBias + c];
      for (let h = 0; h < HIDDEN; h++)
        sum += hidden[h] * weights[last + c * HIDDEN + h];
      scores[c] = sum;
    }
    const highest = Math.max(...scores);
    const powers = scores.map((score) => Math.exp(score - highest));
    const total = powers.reduce((a, b) => a + b);
    return powers.map((power) => power / total);
  }

  /** Returns the average loss, and which way each weight would raise it. */
  measure(lessons: Lesson[]): { loss: number; gradient: Float64Array } {
    const [embed, first, firstBias, last, lastBias] = this.offsets;
    const { weights, inputs, hidden } = this;
    const gradient = new Float64Array(weights.length);
    let loss = 0;
    for (const { before, next } of lessons) {
      const errors = this.chances(before);
      loss -= Math.log(errors[next]) / lessons.length;
      errors[next] -= 1;
      const hiddenErrors = new Float64Array(HIDDEN);
      for (let c = 0; c < errors.length; c++) {
        const error = errors[c] / lessons.length;
        gradient[lastBias + c] += error;
        for (let h = 0; h < HIDDEN; h++) {
          gradient[last + c * HIDDEN + h] += error * hidden[h];
          hiddenErrors[h] += error * weights[last + c * HIDDEN + h];
        }
      }
      const inputErrors = new Float64Array(inputs.length);
      for (let h = 0; h < HIDDEN; h++) {
        const error = hiddenErrors[h] * (1 - hidden[h] ** 2);
        gradient[firstBias + h] += error;
        for (let i = 0; i < inputs.length; i++) {
          const weight = first + h * inputs.length + i;
          gradient[weight] += error * inputs[i];
          inputErrors[i] += error * weights[weight];
        }
      }
      for (let i = 0; i < inputs.length; i++) {
        const letter = before[Math.floor(i / EMBEDDING)];
        gradient[embed + letter * EMBEDDING + (i % EMBEDDING)] +=
          inputErrors[i];
      }
    }
    return { loss, gradient };
  }

  /** One round of training. Returns the loss before the nudge. */
  step(lessons: Lesson[], rate: number): number {
    const { loss, gradient } = this.measure(lessons);
    for (let i = 0; i < gradient.length; i++)
      this.weights[i] -= rate * gradient[i];
    return loss;
  }

  /** Writes a word, one letter at a time, until the model ends it. */
  write(maxLength = 20): string {
    let word = "";
    while (word.length < maxLength) {
      const chances = this.chances(this.context(word));
      let left = this.random() - chances[0];
      let chosen = 0;
      while (left > 0 && chosen < chances.length - 1) left -= chances[++chosen];
      if (chosen === 0) break;
      word += this.letters[chosen];
    }
    return word;
  }

  private context(text: string): number[] {
    return [...text.padStart(CONTEXT, END).slice(-CONTEXT)].map((letter) =>
      this.letters.indexOf(letter),
    );
  }
}
