# llm-tutorial

How language models work, one small idea per screen:
<https://owahltinez.github.io/llm-tutorial>

Every output shown is actual model output. Models run in the browser when they
are small enough; otherwise the page shows a recorded sample and says so.

## Layout

*   `web/chapters.ts`: the list of chapters, in order
*   `web/<chapter>/`: a chapter's screens (`index.html`) and state (`index.ts`)
*   `web/layout.html`, `web/chapter.ts`: the page around every chapter
*   `web/theme.css`: colors for light and dark mode
*   `src/<chapter>/`: a chapter's logic, tests and recorded outputs
*   `scripts/record_<chapter>.py`: records those outputs
*   `scripts/gemma.py`: loads the model most chapters use
*   `scripts/build.ts`: builds the site into `dist/`
*   `scripts/walk.ts`: opens every screen of a chapter and saves screenshots

## Development

```sh
bun install
bun run start # build and serve
bun run test
bun run walk tokenizer # check every screen of a chapter, after a build
```

Pushing to `main` deploys to GitHub Pages.

## Writing a chapter

*   One idea, one picture and at most one control per screen.
*   Short sentences and everyday words. Explain a term the first time it's used.
*   Every number comes from a model or from code running on the page. Recorded
    outputs are labeled as recorded, with the model's name.
*   End with "What to remember": three facts and a pointer to the next chapter.

## Choosing models

| Model          | Used for                                                        |
| -------------- | --------------------------------------------------------------- |
| Gemma 4 E2B    | Everything it can show                                          |
| Mistral 5 Nano | The tokenizer, and mixture of experts                           |
| Olmicro 275M   | Training, because half-trained copies exist, and running memory |
| Dory 2.0 4B    | Looping                                                         |

*   Use Gemma unless it lacks the feature being explained.
*   Pick the newest open model that has the feature and runs on a laptop, and
    pin its version. Use an API only if nothing else works.
*   Mistral 5 Nano and Dory 2.0 need code that isn't released yet. Their scripts
    say which version.
*   Replace Gemma only with a direct successor that has both a base and a chat
    version, and then in every chapter at once.
*   The site itself never downloads a model, so it keeps working if one
    disappears.

The outputs were recorded in December 2026.

## Credits

The tokenizer in chapter 1 and the experts in chapter 12 are from
[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
by Mistral, under the
[Mistral 5 Ecosystem Open-Weight License](src/tokenizer/mistral/LICENSE.txt).
The site serves a copy of that license next to the tokenizer's vocabulary.

Most other outputs come from
[Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) by Google (Apache 2.0).
Chapters 9 and 14 also use
[Olmicro 275M](https://huggingface.co/allenai/olmicro-275m-base) by Ai2 (Apache
2.0). Chapter 13 uses
[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF)
by NVIDIA ([OpenMDW 1.1](https://openmdw.ai/license/1-1/)).
