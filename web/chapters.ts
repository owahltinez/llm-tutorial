export interface Chapter {
  path: string;
  title: string;
  about: string;
}

export const CHAPTERS: Chapter[] = [
  { path: "tokenizer", title: "Tokens", about: "How text becomes numbers" },
  {
    path: "embeddings",
    title: "Embeddings",
    about: "How numbers get meaning",
  },
  {
    path: "attention",
    title: "Attention",
    about: "How one word looks at another",
  },
  {
    path: "heads",
    title: "Many heads",
    about: "Looking for several things at once",
  },
  { path: "mask", title: "The mask", about: "Why a word can't see the future" },
  { path: "mlp", title: "The MLP", about: "Working on each word alone" },
  {
    path: "blocks",
    title: "Stacking blocks",
    about: "Watching a prediction form",
  },
  {
    path: "sampling",
    title: "Choosing a word",
    about: "From scores to text",
  },
  { path: "training", title: "Training", about: "Where the numbers come from" },
  {
    path: "cache",
    title: "The cache",
    about: "Why long chats stay fast",
  },
  {
    path: "assistant",
    title: "Becoming an assistant",
    about: "From autocomplete to chat",
  },
  {
    path: "experts",
    title: "Mixture of experts",
    about: "Using only part of a big model",
  },
  {
    path: "looping",
    title: "Looping",
    about: "Extra thinking that isn't written down",
  },
  {
    path: "memory",
    title: "Running memory",
    about: "Long texts without a growing cache",
  },
];
