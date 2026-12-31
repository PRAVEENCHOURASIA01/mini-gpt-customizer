// Turn pasted text and TXT, Markdown, CSV and PDF files into passages.
// A passage is { text, source, place }: place is a heading, "row 3" or "page 2".

export const LIMITS = { fileMB: 5, chars: 200_000, csvRows: 2_000 };
export const FILE_TYPES = [".txt", ".md", ".csv", ".pdf"];
const PASSAGE_CHARS = 900;

/** A problem with the visitor's data, worded so it can be shown to them directly. */
export class DocumentError extends Error {}

/** `readPdf(bytes)` must resolve to a list of page texts. It is only called for PDF files. */
export async function loadFile(name, bytes, readPdf) {
  const type = name.slice(name.lastIndexOf(".")).toLowerCase();
  if (!FILE_TYPES.includes(type)) {
    throw new DocumentError(`${name} can't be read. Please use a TXT, Markdown, CSV or PDF file.`);
  }
  const mb = bytes.byteLength / 1e6;
  if (mb > LIMITS.fileMB) {
    throw new DocumentError(`${name} is ${mb.toFixed(1)} MB. The limit is ${LIMITS.fileMB} MB per file.`);
  }
  let passages;
  if (type === ".pdf") passages = splitPages(await openPdf(name, bytes, readPdf), name);
  else if (type === ".csv") passages = splitCsv(decode(bytes, name), name);
  else passages = splitText(decode(bytes, name), name);
  if (!passages.length) throw new DocumentError(`${name} has no text in it.`);
  return passages;
}

/** Check the size of everything the visitor has added so far. */
export function checkSize(passages) {
  const total = passages.reduce((sum, p) => sum + p.text.length, 0);
  if (total > LIMITS.chars) {
    throw new DocumentError(
      `That makes ${total.toLocaleString("en")} characters of text. The limit is ` +
        `${LIMITS.chars.toLocaleString("en")} (about 35,000 words). Try a shorter document, or only the part you need.`,
    );
  }
}

function decode(bytes, name) {
  const view = new Uint8Array(bytes);
  const utf16 = (view[0] === 0xff && view[1] === 0xfe) || (view[0] === 0xfe && view[1] === 0xff);
  if (utf16) return new TextDecoder(view[0] === 0xff ? "utf-16le" : "utf-16be").decode(view);
  if (view.includes(0)) throw new DocumentError(`${name} doesn't look like a text file.`);
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(view);
  } catch {
    return new TextDecoder("windows-1252").decode(view);
  }
}

// --- Text and Markdown ---

function headingOf(line) {
  const text = line.trim();
  const markdown = text.match(/^#{1,6}\s+(.+?)\s*#*$/);
  if (markdown) return markdown[1];
  const letters = text.match(/\p{L}/gu) ?? [];
  const allCaps = letters.length >= 3 && text === text.toUpperCase() && text !== text.toLowerCase();
  return allCaps && text.length <= 80 ? text : null;
}

/** Split on headings, then pack paragraphs into passages of up to PASSAGE_CHARS. */
export function splitText(text, source = "Pasted text", place = "") {
  const sections = [{ title: "", lines: [] }];
  for (const line of text.replace(/\r\n?/g, "\n").split("\n")) {
    const title = headingOf(line);
    if (title === null) sections.at(-1).lines.push(line);
    else sections.push({ title, lines: [] });
  }
  return sections.flatMap(({ title, lines }) =>
    pack(lines.join("\n")).map((chunk) => ({
      text: title ? `${title}\n${chunk}` : chunk,
      source,
      place: [place, title].filter(Boolean).join(", "),
    })),
  );
}

function pack(body) {
  const pieces = [];
  for (const raw of body.split(/\n\s*\n/)) {
    const paragraph = raw.trim();
    if (paragraph.length <= PASSAGE_CHARS) {
      pieces.push([paragraph, "\n"]);
      continue;
    }
    for (const sentence of paragraph.split(/(?<=[.!?])\s+|\n/)) {
      for (let i = 0; i < sentence.length; i += PASSAGE_CHARS) {
        pieces.push([sentence.slice(i, i + PASSAGE_CHARS), " "]);
      }
    }
  }
  const chunks = [];
  let current = "";
  for (const [piece, joiner] of pieces) {
    if (!piece) continue;
    if (current && current.length + piece.length + 1 > PASSAGE_CHARS) {
      chunks.push(current);
      // Repeat the last sentence so a fact split across the boundary can still be read.
      const tail = current.split(/(?<=[.!?])\s+/).at(-1);
      current = joiner === " " && tail.length + piece.length < PASSAGE_CHARS ? tail : "";
    }
    current = current ? current + joiner + piece : piece;
  }
  if (current) chunks.push(current);
  return chunks;
}

// --- CSV ---

/** One passage per row, with the column names repeated so each row makes sense alone. */
function splitCsv(text, name) {
  const rows = parseCsv(text).filter((row) => row.some((cell) => cell.trim()));
  if (rows.length < 2) throw new DocumentError(`${name} needs a header row and at least one row of data.`);
  if (rows.length - 1 > LIMITS.csvRows) {
    throw new DocumentError(
      `${name} has ${(rows.length - 1).toLocaleString("en")} rows. The limit is ${LIMITS.csvRows.toLocaleString("en")}.`,
    );
  }
  const header = rows[0].map((h) => h.trim().replaceAll("_", " "));
  return rows.slice(1).map((row, i) => ({
    text: header.flatMap((h, c) => (row[c]?.trim() ? [`${h}: ${row[c].trim()}`] : [])).join("\n"),
    source: name,
    place: `row ${i + 1}`,
  }));
}

export function parseCsv(text) {
  const firstLine = text.slice(0, (text + "\n").indexOf("\n"));
  const delimiter = [",", ";", "\t", "|"].reduce((best, d) =>
    firstLine.split(d).length > firstLine.split(best).length ? d : best,
  );
  const rows = [[""]];
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    const row = rows.at(-1);
    if (quoted) {
      if (c !== '"') row[row.length - 1] += c;
      else if (text[i + 1] === '"') row[row.length - 1] += text[++i];
      else quoted = false;
    } else if (c === '"' && row.at(-1) === "") quoted = true;
    else if (c === delimiter) row.push("");
    else if (c === "\n") rows.push([""]);
    else if (c !== "\r") row[row.length - 1] += c;
  }
  return rows;
}

// --- PDF ---

async function openPdf(name, bytes, readPdf) {
  let pages;
  try {
    pages = await readPdf(bytes);
  } catch (error) {
    if (error?.name === "PasswordException") {
      throw new DocumentError(`${name} is password protected. Please add an unlocked copy.`);
    }
    throw new DocumentError(`${name} couldn't be opened. The PDF may be damaged.`);
  }
  if (!pages.some((page) => page.trim())) {
    throw new DocumentError(`${name} has no readable text. It may be a scan, and scanned PDFs aren't supported.`);
  }
  return pages;
}

function splitPages(pages, name) {
  return pages.flatMap((page, i) => splitText(page, name, `page ${i + 1}`));
}

/** Read page texts with pdf.js, keeping line and paragraph breaks. */
export async function pdfPages(pdfjs, bytes) {
  const pdf = await pdfjs.getDocument({ data: new Uint8Array(bytes) }).promise;
  const pages = [];
  for (let n = 1; n <= pdf.numPages; n++) {
    const { items } = await (await pdf.getPage(n)).getTextContent();
    let text = "";
    let lastY = null;
    for (const item of items) {
      if (!("str" in item)) continue;
      const y = item.transform[5];
      const height = item.height || 10;
      if (lastY !== null && Math.abs(lastY - y) > height * 1.8 && !text.endsWith("\n\n")) {
        text = text.trimEnd() + "\n\n";
      }
      text += item.str + (item.hasEOL ? "\n" : "");
      if (item.str.trim()) lastY = y;
    }
    pages.push(text);
  }
  return pages;
}
