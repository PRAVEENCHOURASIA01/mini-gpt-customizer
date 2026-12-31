// Build the prompt for the pretrained model and turn its output into an answer.

export const NOT_FOUND = "I couldn't find that in your data.";
const MARKER = "NOT_IN_DATA";

const SYSTEM = `You answer questions using only the passages the user gives you.

Rules:
- Use only facts stated in the passages. Never use outside knowledge and never guess.
- If the passages do not contain the answer, reply with exactly ${MARKER} and nothing else. A passage on a similar topic is not enough: the specific thing asked about must be stated.
- If the question has several parts, answer every part.
- For a comparison or a total, state the figures you used, then the result.
- Reply in one to three short sentences. Include exact names, numbers and units.`;

export function buildMessages(question, passages) {
  const blocks = passages.map((p, i) => `[Passage ${i + 1}]\n${p.text}`).join("\n\n");
  return [
    { role: "system", content: SYSTEM },
    { role: "user", content: `${blocks}\n\nQuestion: ${question}` },
  ];
}

// Small models often say "The passages do not mention..." instead of using the marker. When the
// answer opens that way, it means the same thing.
const PROSE_REFUSAL = new RegExp(
  "\\b(passages?|text|documents?|information|data|manual|guide)\\b[^.]*" +
    "\\b(do|does|did|is|are|was|were)(n't| not)\\b[^.]*" +
    "\\b(contain|mention|state|provide|specif|include|indicate|list|say|give|cover|describe|address|available|found)" +
    "|\\bno (information|mention|details?)\\b",
  "i",
);

const PREAMBLE = /^(according to|based on) (the )?(provided )?passages?( \d+)?( provided)?,\s*/i;

const visible = (raw) => raw.replace(/<think>[\s\S]*?(<\/think>|$)/g, "").trim();
const firstSentence = (text) => text.split(/(?<=[.!?])\s/)[0];

/** What the visitor sees for the model's raw output. */
export function clean(raw) {
  const text = visible(raw);
  if (text.includes(MARKER) || PROSE_REFUSAL.test(firstSentence(text))) return NOT_FOUND;
  // Visitors see the source below the answer, so "According to Passage 1," only adds noise.
  return text.replace(PREAMBLE, "").replace(/^\p{Ll}/u, (letter) => letter.toUpperCase());
}

/** True while the output so far could still turn out to be a refusal, so it isn't shown yet. */
export function undecided(raw) {
  const text = visible(raw);
  if (MARKER.startsWith(text.slice(0, MARKER.length))) return true;
  const sentenceDone = /[.!?]\s/.test(text);
  return !sentenceDone && /\b(passages?|provided|no information|no mention)\b/i.test(text);
}

/**
 * The main flow: search, answer, pick the source.
 * `generate(messages, onText)` runs the model, calling onText with the full text so far.
 */
export async function ask(question, index, generate, onText = () => {}) {
  const passages = await index.search(question);
  const raw = await generate(buildMessages(question, passages), (text) => {
    if (!undecided(text)) onText(clean(text));
  });
  const answer = clean(raw) || NOT_FOUND;
  const found = answer !== NOT_FOUND;
  return { answer, found, passages, sources: found ? await index.supporting(question, answer, passages) : [] };
}
