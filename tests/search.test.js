import assert from "node:assert/strict";
import { test } from "node:test";
import { keySentence, PassageIndex } from "../web/lib/search.js";
import { fakeEmbed } from "./helpers/fake-embed.js";

const passage = (text, place) => ({ text, source: "test.txt", place });
const passages = [
  passage("The returns slot is available 24 hours.", "slot"),
  passage("A replacement card has a fee of £3.", "card"),
  passage("Part BG-07 is the rubber seal.", "seal"),
  passage("Dogs must be on a lead.", "dogs"),
];

test("a reworded question finds the passage by meaning", async () => {
  const index = await PassageIndex.build(passages, fakeEmbed);
  assert.equal((await index.search("Can I come at night?"))[0].place, "slot");
});

test("an exact code finds the passage by keyword", async () => {
  const index = await PassageIndex.build(passages, fakeEmbed);
  assert.equal((await index.search("What is BG-07?"))[0].place, "seal");
});

test("search returns at most the number asked for", async () => {
  const index = await PassageIndex.build(passages, fakeEmbed);
  assert.equal((await index.search("fee", 2)).length, 2);
});

test("the source shown is the passage that contains the answer", async () => {
  const index = await PassageIndex.build(passages, fakeEmbed);
  const [best] = await index.supporting("How much is a new card?", "A replacement card costs £3.", passages);
  assert.equal(best.place, "card");
});

test("indexing reports progress up to 1", async () => {
  const seen = [];
  await PassageIndex.build(Array(40).fill(passages[0]), fakeEmbed, (done) => seen.push(done));
  assert.equal(seen.at(-1), 1);
  assert.equal(seen.length, 3);
});

test("the highlighted line is the one that supports the answer", () => {
  const text = "Magazines: 7 days\nDVDs and video games: 5 days\nBooks: 21 days";
  assert.equal(keySentence(text, "How long can I keep a DVD?", "You can borrow DVDs for 5 days."), "DVDs and video games: 5 days");
  assert.equal(keySentence("Nothing shared.", "xyz", "abc"), "");
});
