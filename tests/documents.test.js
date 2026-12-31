import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as pdfjs from "pdfjs-dist/legacy/build/pdf.mjs";
import { checkSize, DocumentError, LIMITS, loadFile, parseCsv, pdfPages, splitText } from "../web/lib/documents.js";

const bytes = (text) => new TextEncoder().encode(text);
const readPdf = (data) => pdfPages(pdfjs, data);

/** A small real PDF with one line of text per page. */
function makePdf(lines) {
  const objects = ["<< /Type /Catalog /Pages 2 0 R >>"];
  const kids = lines.map((_, i) => `${4 + i * 2} 0 R`).join(" ");
  objects.push(`<< /Type /Pages /Kids [${kids}] /Count ${lines.length} >>`);
  objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
  lines.forEach((line, i) => {
    const stream = line ? `BT /F1 12 Tf 72 720 Td (${line}) Tj ET` : "";
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents ${5 + i * 2} 0 R /Resources << /Font << /F1 3 0 R >> >> >>`,
      `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`,
    );
  });
  let pdf = "%PDF-1.4\n";
  const offsets = objects.map((object, i) => {
    const at = pdf.length;
    pdf += `${i + 1} 0 obj\n${object}\nendobj\n`;
    return at;
  });
  const xref = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  pdf += offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("");
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`;
  return bytes(pdf);
}

test("Markdown headings become the place of each passage", async () => {
  const passages = await loadFile("guide.md", bytes("# Guide\n\nIntro.\n\n## Late fees\n\n20p a day."));
  assert.deepEqual(passages.map((p) => p.place), ["Guide", "Late fees"]);
  assert.equal(passages[1].text, "Late fees\n20p a day.");
  assert.equal(passages[1].source, "guide.md");
});

test("capital-letter lines count as headings in plain text", () => {
  const passages = splitText("9. DESCALING\nUse one sachet.\n\nIt takes 25 minutes.");
  assert.equal(passages.length, 1);
  assert.equal(passages[0].place, "9. DESCALING");
});

test("long text is split without losing any words", () => {
  const sentences = Array.from({ length: 200 }, (_, i) => `Fact number ${i} is here.`);
  const passages = splitText(sentences.join(" "));
  assert.ok(passages.length > 3);
  assert.ok(passages.every((p) => p.text.length <= 950));
  for (const s of sentences) assert.ok(passages.some((p) => p.text.includes(s)), s);
});

test("text with no spaces or line breaks is still split", () => {
  assert.ok(splitText("x".repeat(5000)).every((p) => p.text.length <= 950));
});

test("each CSV row keeps its column names", async () => {
  const [row] = await loadFile("shop.csv", bytes('name,price_gbp,note\n"Tent, small",189,"says ""hi"""\n'));
  assert.equal(row.text, 'name: Tent, small\nprice gbp: 189\nnote: says "hi"');
  assert.equal(row.place, "row 1");
});

test("CSV files may use semicolons, and line breaks inside quotes", () => {
  assert.deepEqual(parseCsv('a;b\r\n"x\ny";2'), [["a", "b"], ["x\ny", "2"]]);
});

test("PDF text is read page by page", async () => {
  const passages = await loadFile("two.pdf", makePdf(["The gate code is 4417.", "Bins go out on Tuesday."]), readPdf);
  assert.deepEqual(passages.map((p) => p.place), ["page 1", "page 2"]);
  assert.match(passages[0].text, /gate code is 4417/);
});

test("problems are explained in plain language", async () => {
  const cases = [
    ["photo.png", bytes("x"), /can't be read\. Please use/],
    ["empty.txt", bytes("  \n"), /no text in it/],
    ["binary.txt", new Uint8Array([72, 0, 1, 2]), /doesn't look like a text file/],
    ["header.csv", bytes("a,b\n"), /needs a header row and at least one row/],
    ["big.txt", new Uint8Array(LIMITS.fileMB * 1e6 + 1e5), /The limit is 5 MB/],
    ["scan.pdf", makePdf([""]), /scanned PDFs aren't supported/],
    ["broken.pdf", bytes("not a pdf"), /may be damaged/],
  ];
  for (const [name, data, message] of cases) {
    await assert.rejects(loadFile(name, data, readPdf), (error) => {
      assert.ok(error instanceof DocumentError, name);
      assert.match(error.message, message);
      return true;
    });
  }
});

test("too much text in total is refused", () => {
  assert.throws(() => checkSize([{ text: "x".repeat(LIMITS.chars + 1) }]), /The limit is 200,000/);
});

test("older encodings are read correctly", async () => {
  const [passage] = await loadFile("old.txt", new Uint8Array([0x63, 0x61, 0x66, 0xe9]));
  assert.equal(passage.text, "café");
});

test("every sample dataset loads", async () => {
  const { SAMPLES } = await import("../web/samples/index.js");
  for (const { file, questions } of SAMPLES) {
    const passages = await loadFile(file, readFileSync(new URL(`../web/samples/${file}`, import.meta.url)));
    assert.ok(passages.length > 10, file);
    assert.ok(questions.length >= 3, file);
  }
});
