# llm-tutorial

How language models work, one small idea per screen:
<https://owahltinez.github.io/llm-tutorial>

Every output shown is actual model output. Models run in the browser when they
are small enough; otherwise the page shows a recorded sample and says so.

## Layout

*   `web/index.*`: the list of chapters
*   `web/tokenizer/`: chapter 1, Mistral's tokenizer running live
*   `web/theme.css`: colors for light and dark mode
*   `src/tokenizer/merges.ts`: byte-pair merging, one step at a time
*   `src/tokenizer/encoder.ts`: turns text into token IDs
*   `src/tokenizer/*.json`: outputs recorded from Mistral's and OpenAI's own
    libraries, for the comparison screen and the tests
*   `scripts/record_tokens.py`: records those files
*   `scripts/build.ts`: builds the site into `dist/`

## Development

```sh
bun install
bun run start # build and serve
bun run test
```

Pushing to `main` deploys to GitHub Pages.

## Credits

The tokenizer is from
[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
by Mistral, under the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
The site serves a copy of that license next to the tokenizer's vocabulary.
