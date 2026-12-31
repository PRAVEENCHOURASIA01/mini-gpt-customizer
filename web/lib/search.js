// Find the passages most relevant to a question. Two rankings are combined: meaning
// (embeddings) finds reworded questions, keywords (BM25) finds exact names, codes and numbers.

export const EMBEDDING_MODEL = "Xenova/bge-small-en-v1.5";
export const TOP_K = 6;
// A reworded question may share no keywords with the right passage, so meaning counts for more.
const MEANING_WEIGHT = 2;
const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
const STOPWORDS = new Set(
  ("a an and are as at be but by can could do does for from have how i if in is it its me my of on or our " +
    "that the their them there they this to was what when where which who why will with would you your").split(" "),
);

export function words(text) {
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [])
    .filter((w) => !STOPWORDS.has(w))
    .map((w) => (w.length > 3 && w.endsWith("s") ? w.slice(0, -1) : w));
}

const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const order = (scores) => scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);

/** An in-memory index. `embed(texts)` must resolve to one unit-length vector per text. */
export class PassageIndex {
  static async build(passages, embed, onProgress = () => {}) {
    const index = new PassageIndex();
    index.passages = passages;
    index.embed = embed;
    index.vectors = [];
    for (let i = 0; i < passages.length; i += 16) {
      index.vectors.push(...(await embed(passages.slice(i, i + 16).map((p) => p.text))));
      onProgress(Math.min(1, (i + 16) / passages.length));
    }
    index.counts = passages.map((p) => {
      const counts = new Map();
      for (const w of words(p.text)) counts.set(w, (counts.get(w) ?? 0) + 1);
      return counts;
    });
    index.lengths = index.counts.map((c) => [...c.values()].reduce((a, b) => a + b, 0));
    index.documentFrequency = new Map();
    for (const c of index.counts) {
      for (const w of c.keys()) index.documentFrequency.set(w, (index.documentFrequency.get(w) ?? 0) + 1);
    }
    return index;
  }

  keywordScores(question, k1 = 1.5, b = 0.75) {
    const n = this.passages.length;
    const average = this.lengths.reduce((a, c) => a + c, 0) / n || 1;
    const scores = new Array(n).fill(0);
    for (const word of new Set(words(question))) {
      const df = this.documentFrequency.get(word);
      if (!df) continue;
      const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
      this.counts.forEach((counts, i) => {
        const tf = counts.get(word) ?? 0;
        if (tf) scores[i] += (idf * tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * this.lengths[i]) / average));
      });
    }
    return scores;
  }

  /** The best passages, most relevant first. */
  async search(question, topK = TOP_K) {
    const [query] = await this.embed([QUERY_PREFIX + question]);
    const fused = new Array(this.passages.length).fill(0);
    const rankings = [
      [this.vectors.map((v) => dot(v, query)), MEANING_WEIGHT],
      [this.keywordScores(question), 1],
    ];
    for (const [scores, weight] of rankings) {
      order(scores).forEach(([score, i], rank) => {
        if (score > 0) fused[i] += weight / (10 + rank); // reciprocal rank fusion
      });
    }
    return order(fused).slice(0, topK).map(([, i]) => this.passages[i]);
  }

  /** The one or two passages that best back up an answer, to show as its source. */
  async supporting(question, answer, candidates, limit = 2) {
    const known = [...new Set(words(answer))].filter((w) => this.documentFrequency.has(w));
    const weight = (w) => 1 / this.documentFrequency.get(w); // rare words say more about the source
    const total = known.reduce((sum, w) => sum + weight(w), 0) || 1;
    const [vector] = await this.embed([`${question} ${answer}`]);
    const scored = candidates.map((passage) => {
      const i = this.passages.indexOf(passage);
      const overlap = known.filter((w) => this.counts[i].has(w)).reduce((sum, w) => sum + weight(w), 0) / total;
      return [overlap + dot(this.vectors[i], vector), passage];
    });
    scored.sort((a, b) => b[0] - a[0]);
    return scored.slice(0, limit).filter(([s]) => s >= 0.75 * scored[0][0]).map(([, p]) => p);
  }
}

/** The sentence or line of a passage that shares most with the answer, for highlighting. */
export function keySentence(passageText, question, answer) {
  const wanted = new Map(words(question).map((w) => [w, 1]));
  for (const w of words(answer)) wanted.set(w, 2);
  let best = "";
  let bestScore = 0;
  for (const part of passageText.split(/(?<=[.!?])\s+|\n/)) {
    const found = new Set(words(part));
    let score = 0;
    for (const w of found) score += (wanted.get(w) ?? 0) * (/\d/.test(w) ? 2 : 1);
    score /= Math.sqrt(found.size + 4); // don't always favour the longest sentence
    if (score > bestScore) [best, bestScore] = [part, score];
  }
  return best;
}
