// Score the app on the test questions, using the same code and model files as the web page.
//
//   node eval/run.js                                          main test set
//   node eval/run.js --questions eval/holdout/questions.json  held-out set
//   node eval/run.js --search-only                            check passage search without the model
//   node eval/run.js --model <id> --dtype q4f16               try another model
//   options: --device webgpu|cpu  --dataset <part of file name>  --out results.json

import { readFileSync, writeFileSync } from "node:fs";
import { basename } from "node:path";
import { parseArgs } from "node:util";
import * as transformers from "@huggingface/transformers";
import { ask } from "../web/lib/answer.js";
import { loadFile } from "../web/lib/documents.js";
import { CHAT_MODEL, loadEmbedder, loadGenerator } from "../web/lib/models.js";
import { PassageIndex } from "../web/lib/search.js";
import { isCorrect, loadQuestions, summarise } from "./scoring.js";

const { values: args } = parseArgs({
  options: {
    questions: { type: "string", default: "eval/questions.json" },
    model: { type: "string", default: CHAT_MODEL.id },
    dtype: { type: "string", default: CHAT_MODEL.dtype },
    device: { type: "string", default: "webgpu" },
    dataset: { type: "string", default: "" },
    out: { type: "string" },
    "search-only": { type: "boolean", default: false },
  },
});
transformers.env.cacheDir = ".cache";

const embed = await loadEmbedder(transformers, { device: "cpu" });
const generate = args["search-only"]
  ? null
  : await loadGenerator(transformers, { model: { id: args.model, dtype: args.dtype }, device: args.device });

const containsAll = (evidence, passages) => evidence.every((e) => passages.some((p) => p.text.includes(e)));
const rows = [];
for (const { file, questions } of loadQuestions(args.questions)) {
  if (!file.includes(args.dataset)) continue;
  const index = await PassageIndex.build(await loadFile(basename(file), readFileSync(file)), embed);
  for (const q of questions) {
    const { id, type, question, expected, evidence } = q;
    const row = { id, type, question, expected };
    if (!generate) {
      if (evidence) row.passagesFound = containsAll(evidence, await index.search(question));
      if (row.passagesFound === false) console.log(`MISSED ${id} ${question}`);
    } else {
      const started = performance.now();
      const result = await ask(question, index, generate);
      row.answer = result.answer;
      row.correct = isCorrect(q, result.answer);
      row.seconds = Math.round((performance.now() - started) / 10) / 100;
      if (evidence) row.passagesFound = containsAll(evidence, result.passages);
      if (evidence && result.found) row.sourceShown = evidence.some((e) => containsAll([e], result.sources));
      if (!row.correct) console.log(`WRONG ${id} (passages found: ${row.passagesFound}) ${question}\n   -> ${row.answer}`);
    }
    rows.push(row);
  }
}

const count = (key) => {
  const checked = rows.filter((r) => key in r);
  return `${checked.filter((r) => r[key]).length}/${checked.length}`;
};
const summary = { passagesFound: count("passagesFound") };
if (generate) {
  Object.assign(summary, summarise(rows), { sourceShown: count("sourceShown") });
  summary.medianSeconds = rows.map((r) => r.seconds).sort((a, b) => a - b)[rows.length >> 1];
}
console.log(JSON.stringify(summary));
if (args.out) {
  const system = `${args.model} (${args.dtype}, ${args.device})`;
  writeFileSync(args.out, JSON.stringify({ system, summary, rows }, null, 1) + "\n");
}
