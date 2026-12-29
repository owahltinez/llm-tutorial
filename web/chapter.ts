import { initMancha } from "mancha/browser";

// Matches duration-150 in the layout.
const FADE_MS = 150;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

interface Shell {
  step: number;
  stepCount: number;
  shown: number;
  fading: boolean;
  ready: boolean;
  failed: boolean;
  goTo(step: number): void;
}

/** Runs a chapter: its own state and methods, plus moving between screens. */
export async function startChapter<T extends object>(
  own: T & ThisType<T & Shell>,
  load?: () => Promise<void>,
) {
  let $ = {} as Shell;
  let stepCount = 1;
  const hashStep = () =>
    Math.min(Math.max(Number(location.hash.slice(1)) || 1, 1), stepCount);
  const shell: Shell = {
    step: 1,
    stepCount,
    shown: 1,
    fading: false,
    ready: !load,
    failed: false,
    goTo(step) {
      location.hash = String(step);
    },
  };

  await initMancha({
    target: "body",
    css: ["utils"],
    state: { ...shell, ...own } as Record<string, unknown>,
    // The page stays hidden until this resolves, so downloads start after.
    callback: async (renderer) => {
      $ = renderer.$ as unknown as Shell;
      stepCount = document.querySelectorAll("section").length;
      $.stepCount = stepCount;
      $.step = $.shown = hashStep();
      await renderer.mount(document.body);
    },
  });

  window.addEventListener("hashchange", async () => {
    $.step = hashStep();
    if (!reducedMotion.matches) {
      $.fading = true;
      await new Promise((done) => setTimeout(done, FADE_MS));
    }
    $.shown = $.step;
    $.fading = false;
    scrollTo(0, 0);
  });
  window.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement) return;
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key] ?? 0;
    const step = $.step + move;
    if (move && step >= 1 && step <= stepCount) $.goTo(step);
  });

  if (!load) return;
  try {
    await load();
    $.ready = true;
  } catch (error) {
    console.error("chapter data failed to load", { error });
    $.failed = true;
  }
}
