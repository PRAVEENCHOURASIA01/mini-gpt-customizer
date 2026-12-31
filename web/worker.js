// Runs both models off the main thread so the page stays responsive.
// Nothing in here sends the visitor's text anywhere: the only network requests fetch model files.

import * as transformers from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js";
import { ask } from "./lib/answer.js";
import { loadEmbedder, loadGenerator } from "./lib/models.js";
import { PassageIndex } from "./lib/search.js";

let embedder;
let index;
let generate;

/** Report overall download progress as a fraction, given the expected total size. */
function tracker(totalMB, report) {
  const loaded = new Map();
  return (event) => {
    if (event.status !== "progress") return;
    loaded.set(event.file, event.loaded);
    const mb = [...loaded.values()].reduce((a, b) => a + b, 0) / 1e6;
    report({ mb: Math.min(mb, totalMB), totalMB });
  };
}

const tasks = {
  async index({ passages }, report) {
    index = null;
    embedder ??= loadEmbedder(transformers, { device: "wasm", progress_callback: tracker(34, report) }).catch((error) => {
      embedder = undefined; // allow another try
      throw error;
    });
    const embed = await embedder;
    index = await PassageIndex.build(passages, embed, (done) => report({ done }));
  },

  async load({ model, device }, report) {
    generate = await loadGenerator(transformers, {
      model,
      device,
      progress_callback: tracker(model.sizes[model.dtype], report),
    });
    // The first run prepares the graphics chip, so do it now and not during the first question.
    await generate([{ role: "user", content: "Say OK." }]);
  },

  search: ({ question }) => index.search(question),

  ask: ({ question }, report) => ask(question, index, generate, (text) => report({ text })),
};

// One task at a time: the models can't be used by two requests at once.
let queue = Promise.resolve();
self.onmessage = ({ data: { id, task, args } }) => {
  queue = queue.then(async () => {
    try {
      const result = await tasks[task](args, (progress) => self.postMessage({ id, progress }));
      self.postMessage({ id, result });
    } catch (error) {
      self.postMessage({ id, error: String(error?.message ?? error) });
    }
  });
};
