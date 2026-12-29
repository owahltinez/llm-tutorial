import { initMancha } from "mancha/browser";

initMancha({
  target: "body",
  css: ["utils"],
  state: {
    chapters: [
      {
        title: "Tokens",
        about: "How text becomes numbers",
        href: "tokenizer/",
      },
      { title: "Embeddings", about: "How numbers get meaning" },
      { title: "Attention", about: "How one word looks at another" },
      { title: "Many heads", about: "Looking for several things at once" },
      { title: "The mask", about: "Why a word can't see the future" },
      { title: "The MLP", about: "Thinking about what was found" },
      { title: "Stacking blocks", about: "Watching a prediction form" },
      { title: "Choosing a word", about: "From scores to text" },
      { title: "Training", about: "Where the numbers come from" },
      {
        title: "The cache",
        about: "Why long chats don't get slower and slower",
      },
      { title: "What has changed", about: "How models improved since GPT-2" },
      { title: "Becoming an assistant", about: "From autocomplete to chat" },
      { title: "Mixture of experts", about: "Using only part of a big model" },
      { title: "Newer ideas", about: "Looping and running memory" },
    ],
  },
});
