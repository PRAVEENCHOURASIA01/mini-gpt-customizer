import assert from "node:assert/strict";
import { test } from "node:test";
import { isCorrect } from "../eval/scoring.js";
import { ask, clean, NOT_FOUND, undecided } from "../web/lib/answer.js";
import { loadFile } from "../web/lib/documents.js";
import { PassageIndex } from "../web/lib/search.js";
import { fakeEmbed } from "./helpers/fake-embed.js";

const guide = new TextEncoder().encode("# Guide\n\n## Cards\n\nA new card has a fee of £3.\n\n## Dogs\n\nDogs must be on a lead.");

/** A stand-in model that writes `reply` a few letters at a time and records what it was sent. */
function fakeModel(reply) {
  const model = async (messages, onText) => {
    model.messages = messages;
    for (let i = 3; i < reply.length + 3; i += 3) onText(reply.slice(0, i));
    return reply;
  };
  return model;
}

test("document to answer: finds the passage, streams, and shows the source", async () => {
  const index = await PassageIndex.build(await loadFile("guide.md", guide), fakeEmbed);
  const model = fakeModel("A new card costs £3.");
  const shown = [];
  const result = await ask("What is the price of a new card?", index, model, (text) => shown.push(text));

  assert.match(model.messages[1].content, /A new card has a fee of £3\.[\s\S]*Question: What is the price of a new card\?$/);
  assert.equal(result.answer, "A new card costs £3.");
  assert.equal(result.sources[0].place, "Cards");
  assert.ok(shown.length > 1);
  assert.equal(shown.at(-1), result.answer);
});

test("when the answer isn't there, it says so and shows no source", async () => {
  const index = await PassageIndex.build(await loadFile("guide.md", guide), fakeEmbed);
  const shown = [];
  const result = await ask("Is there a café?", index, fakeModel("NOT_IN_DATA"), (text) => shown.push(text));
  assert.deepEqual([result.answer, result.found, result.sources], [NOT_FOUND, false, []]);
  assert.deepEqual(shown, []); // the marker never flashes up on screen
});

test("refusals in the model's own words are recognised", () => {
  for (const raw of [
    "The provided passages do not contain any information regarding the cost.",
    "No, the passages do not state whether it has Wi-Fi.",
    "The manual doesn't mention a brand. You could try any.",
    "There is no information about parking.",
  ]) assert.equal(clean(raw), NOT_FOUND, raw);
});

test("real answers that contain a 'not' are kept", () => {
  for (const raw of [
    "No, cockerels are not allowed.",
    "Seals are not covered by the warranty.",
    "The £2 charge is not refunded. The passages do not say why.",
  ]) assert.equal(clean(raw), raw);
});

test("noise around the answer is removed", () => {
  assert.equal(clean("According to Passage 1, the tank holds 1.8 litres."), "The tank holds 1.8 litres.");
  assert.equal(clean("<think>\nhm\n</think>\n\nFive days."), "Five days.");
});

test("streaming waits until the text can't be a refusal", () => {
  assert.equal(undecided("NOT_IN"), true);
  assert.equal(undecided("The provided passages do"), true);
  assert.equal(undecided("Nine o'clock"), false);
});

test("the scorer needs every fact and rejects listed false claims", () => {
  const question = { type: "direct", facts: [["\\b14\\b"], ["Room D"]], wrong: ["Room C"] };
  assert.equal(isCorrect(question, "Room D seats 14."), true);
  assert.equal(isCorrect(question, "Room D."), false);
  assert.equal(isCorrect(question, "Room D and Room C seat 14."), false);
  assert.equal(isCorrect({ type: "unanswerable" }, NOT_FOUND), true);
  assert.equal(isCorrect({ type: "unanswerable" }, "It costs £5."), false);
});
