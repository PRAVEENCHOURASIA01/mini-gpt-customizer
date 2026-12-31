// One scorer for every system, old and new.
//
// An answerable question is correct when the answer contains every expected fact, makes no listed
// false claim, and is not a refusal. An unanswerable one is correct when the system says the answer isn't in the data.
//
//   node eval/scoring.js results.json    rescore a saved results file

import { readFileSync, writeFileSync } from "node:fs";

const REFUSAL = new RegExp(
  "(couldn't|could not|can't|cannot|didn't|did not) find (that|this|it|the answer|an answer)" +
    "|(isn't|is not|not) (in|mentioned in|covered in) (the|your|this) (data|document|text)" +
    "|(do not|don't) know",
  "i",
);

export const isRefusal = (answer) => REFUSAL.test(answer);

export function isCorrect(question, answer) {
  if (question.type === "unanswerable") return isRefusal(answer);
  if (isRefusal(answer)) return false;
  const matches = (pattern) => new RegExp(pattern, "i").test(answer);
  if (question.wrong?.some(matches)) return false;
  return question.facts.every((group) => group.some(matches));
}

export function summarise(rows) {
  const score = (selected) => {
    const correct = selected.filter((r) => r.correct).length;
    return { correct, total: selected.length, percent: Math.round((1000 * correct) / selected.length) / 10 };
  };
  const types = [...new Set(rows.map((r) => r.type))];
  return {
    answerable: score(rows.filter((r) => r.type !== "unanswerable")),
    unanswerable: score(rows.filter((r) => r.type === "unanswerable")),
    byType: Object.fromEntries(types.map((t) => [t, score(rows.filter((r) => r.type === t))])),
  };
}

export function loadQuestions(path) {
  return JSON.parse(readFileSync(path, "utf8")).datasets;
}

if (process.argv[1]?.endsWith("scoring.js")) {
  const questions = ["eval/questions.json", "eval/holdout/questions.json"].flatMap(loadQuestions).flatMap((d) => d.questions);
  for (const file of process.argv.slice(2)) {
    const results = JSON.parse(readFileSync(file, "utf8"));
    for (const row of results.rows) row.correct = isCorrect(questions.find((q) => q.id === row.id), row.answer);
    results.summary = { ...results.summary, ...summarise(results.rows) };
    writeFileSync(file, JSON.stringify(results, null, 1) + "\n");
    console.log(file, JSON.stringify(results.summary));
  }
}
