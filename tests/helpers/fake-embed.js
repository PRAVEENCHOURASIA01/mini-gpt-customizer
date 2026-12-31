import { words } from "../../web/lib/search.js";

// A tiny stand-in for the embedding model: it knows that a few words mean similar things.
const TOPICS = [["night", "24", "hour"], ["fee", "cost", "price"], ["tent", "camping"], ["dog", "pet"]];
export async function fakeEmbed(texts) {
  return texts.map((text) => {
    const found = new Set(words(text));
    const vector = TOPICS.map((topic) => (topic.some((w) => found.has(w)) ? 1 : 0.01));
    const length = Math.hypot(...vector);
    return vector.map((v) => v / length);
  });
}
