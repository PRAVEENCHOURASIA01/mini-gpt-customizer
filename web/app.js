import { checkSize, DocumentError, loadFile, pdfPages, splitText } from "./lib/documents.js";
import { CHAT_MODELS } from "./lib/models.js";
import { keySentence } from "./lib/search.js";
import { SAMPLES } from "./samples/index.js";

const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@5.7.284/build/";
const $ = (id) => document.getElementById(id);

// --- Talking to the worker ---

let worker;
let nextId = 0;
const waiting = new Map();

function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data: { id, progress, result, error } }) => {
    const request = waiting.get(id);
    if (progress) return request.onProgress(progress);
    waiting.delete(id);
    if (error === undefined) request.resolve(result);
    else request.reject(new Error(error));
  };
  worker.onerror = (event) => {
    for (const { reject } of waiting.values()) reject(new Error(event.message || "The model stopped unexpectedly."));
    waiting.clear();
  };
}

function run(task, args = {}, onProgress = () => {}) {
  return new Promise((resolve, reject) => {
    waiting.set(++nextId, { resolve, reject, onProgress });
    worker.postMessage({ id: nextId, task, args });
  });
}

// --- Data ---

const ownDocuments = []; // { name, passages }
let active = null; // a sample id, or "own"
let indexing = Promise.resolve();
let indexVersion = 0;

function showError(element, message) {
  element.textContent = message;
  element.hidden = !message;
}

function choose(id) {
  active = id;
  for (const button of $("choices").children) button.setAttribute("aria-pressed", button.dataset.id === id);
  const sample = SAMPLES.find((s) => s.id === id);
  $("own").hidden = Boolean(sample);
  $("sample-about").hidden = $("sample-view").hidden = !sample;
  $("sample-view").open = false;
  $("answers").replaceChildren();
  showError($("data-error"), "");
  showSuggestions(sample?.questions ?? []);
  if (!sample) return useOwnDocuments();

  $("sample-about").textContent = sample.about;
  useData(async () => {
    const response = await fetch(`samples/${sample.file}`);
    if (!response.ok) throw new Error(`Sample not found (${response.status})`);
    const bytes = await response.arrayBuffer();
    if (active === id) $("sample-text").textContent = new TextDecoder().decode(bytes);
    return loadFile(sample.file, bytes);
  });
}

function useOwnDocuments() {
  const passages = ownDocuments.flatMap((d) => d.passages);
  if (passages.length) return useData(async () => passages);
  indexVersion++;
  $("submit").disabled = true;
  $("data-status").textContent = "Add some text or a file, then ask about it.";
}

/**
 * Switch to new data. `indexing` is replaced straight away, before anything has loaded, so a
 * question asked in the meantime waits for the new data and is never answered from the old.
 */
function useData(getPassages) {
  const version = ++indexVersion;
  const status = (text) => version === indexVersion && ($("data-status").textContent = text);
  $("submit").disabled = false;
  status("Preparing your data");
  indexing = (async () => {
    const passages = await getPassages();
    if (version !== indexVersion) return;
    await run("index", { passages }, ({ mb, totalMB, done }) => {
      if (done !== undefined) status(`Preparing your data: ${Math.round(done * 100)}%`);
      else status(`Downloading the search tool: ${Math.round(mb)} of ${totalMB} MB`);
    });
    status(`Ready. Split into ${passages.length} ${passages.length === 1 ? "passage" : "passages"}.`);
  })();
  indexing.catch((error) => {
    console.error(error);
    if (version !== indexVersion) return;
    status("");
    showError($("data-error"), "Your data couldn't be prepared. Check your connection, then reload the page.");
  });
}

function addDocuments(added) {
  checkSize([...ownDocuments.flatMap((d) => d.passages), ...added.flatMap((d) => d.passages)]);
  ownDocuments.push(...added);
  showDocuments();
}

function showDocuments() {
  $("documents").replaceChildren(
    ...ownDocuments.map((doc) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = doc.name;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", `Remove ${doc.name}`);
      remove.onclick = () => {
        ownDocuments.splice(ownDocuments.indexOf(doc), 1);
        showDocuments();
      };
      item.append(name, remove);
      return item;
    }),
  );
  useOwnDocuments();
}

let pdfjs;
async function readPdf(bytes) {
  pdfjs ??= await import(`${PDFJS}pdf.min.mjs`);
  pdfjs.GlobalWorkerOptions.workerSrc = `${PDFJS}pdf.worker.min.mjs`;
  return pdfPages(pdfjs, bytes);
}

async function addFiles(files) {
  showError($("data-error"), "");
  $("data-status").textContent = "Reading your files";
  const added = [];
  const problems = [];
  for (const file of files) {
    try {
      added.push({ name: file.name, passages: await loadFile(file.name, await file.arrayBuffer(), readPdf) });
    } catch (error) {
      problems.push(error instanceof DocumentError ? error.message : `${file.name} couldn't be read.`);
    }
  }
  try {
    if (added.length) addDocuments(added);
  } catch (error) {
    problems.push(error.message);
  }
  if (problems.length) {
    showError($("data-error"), problems.join(" "));
    if ($("data-status").textContent === "Reading your files") $("data-status").textContent = "";
  }
}

$("add-text").onclick = () => {
  showError($("data-error"), "");
  const text = $("paste").value;
  try {
    const name = `Pasted text ${ownDocuments.filter((d) => d.name.startsWith("Pasted")).length + 1}`;
    const passages = splitText(text, name);
    if (!passages.length) throw new DocumentError("There's no text to add yet. Paste some into the box first.");
    addDocuments([{ name, passages }]);
    $("paste").value = "";
  } catch (error) {
    showError($("data-error"), error.message);
  }
};
$("files").onchange = async (event) => {
  await addFiles([...event.target.files]);
  event.target.value = "";
};
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") addFiles([...event.dataTransfer.files]);
  });
}

// --- Model ---

const phone = navigator.userAgentData?.mobile ?? /iPhone|iPad|Android/i.test(navigator.userAgent);
let modelState = "none"; // none, loading, ready, unavailable
let dtype = "q4f16";
let modelReady = Promise.resolve();

async function setUpModelChoice() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (!adapter) return showSearchOnly();
  const halfFloats = adapter.features.has("shader-f16");
  if (!halfFloats) dtype = "q4";
  const labels = {
    standard: ["Standard", "Best answers. Needs a fairly recent computer."],
    light: ["Light", "Quicker to get, but makes more mistakes and sometimes answers when it should say it can't."],
  };
  const offered = halfFloats ? ["standard", "light"] : ["light"]; // only the light q4 build is tested
  const preferred = phone || !halfFloats ? "light" : "standard";
  $("model-options").replaceChildren(
    ...offered.map((key) => {
      const size = CHAT_MODELS[key].sizes[dtype];
      const label = document.createElement("label");
      const input = Object.assign(document.createElement("input"), { type: "radio", name: "model", value: key });
      input.checked = key === preferred;
      input.onchange = labelStart;
      const title = document.createElement("span");
      title.textContent = `${labels[key][0]}, ${sizeText(size)}`;
      const about = document.createElement("small");
      about.textContent = labels[key][1];
      label.append(input, title, about);
      return label;
    }),
  );
  if (phone) {
    showError($("model-note"), "Use Wi-Fi for the download. Some phones don't have enough memory; if the page reloads by itself, use a computer.");
  }
  labelStart();

  const saved = await savedModel(offered);
  if (saved) loadModel(saved);
}

/** Without WebGPU the model can't run, but passage search still works. */
function showSearchOnly() {
  modelState = "unavailable";
  $("model-choose").replaceChildren(
    element("h3", "", "This browser can only find passages"),
    element("p", "", "Written answers need WebGPU, which this browser doesn't offer. You can still ask questions and see the best matching passages. For written answers, use an up-to-date Chrome, Edge or Safari."),
  );
}

const sizeText = (mb) => (mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`);
const chosen = () => $("model-options").querySelector("input:checked").value;
function labelStart() {
  $("model-start").textContent = `Download model (${sizeText(CHAT_MODELS[chosen()].sizes[dtype])})`;
}

/** A model fully downloaded on an earlier visit, if the browser still has it. */
async function savedModel(offered) {
  try {
    const key = localStorage.getItem("model");
    if (!offered.includes(key) || localStorage.getItem("dtype") !== dtype) return null;
    const cache = await caches.open("transformers-cache");
    return (await cache.keys()).some((r) => r.url.includes(CHAT_MODELS[key].id)) ? key : null;
  } catch {
    return null;
  }
}

function loadModel(key) {
  const model = { ...CHAT_MODELS[key], dtype };
  modelState = "loading";
  $("model").hidden = false;
  $("model-choose").hidden = true;
  $("model-loading").hidden = false;
  showError($("model-error"), "");
  $("model-status").textContent = "Starting the model";
  $("model-progress").removeAttribute("value");
  const started = performance.now();

  modelReady = run("load", { model, device: "webgpu" }, ({ mb, totalMB }) => {
    $("model-progress").value = mb / totalMB;
    if (mb >= totalMB * 0.995) {
      $("model-status").textContent = "Starting the model";
      $("model-progress").removeAttribute("value");
      return;
    }
    const seconds = (performance.now() - started) / 1000;
    const left = seconds > 3 ? `, ${timeText(((totalMB - mb) * seconds) / mb)} left` : "";
    $("model-status").textContent = `Loading the model: ${Math.round(mb)} of ${totalMB} MB${left}`;
  });
  modelReady.then(
    () => {
      modelState = "ready";
      $("model").hidden = true;
      try {
        localStorage.setItem("model", key);
        localStorage.setItem("dtype", dtype);
      } catch {} // private windows may refuse; the model just isn't loaded automatically next time
    },
    (error) => {
      console.error(error);
      modelState = "none";
      $("model-loading").hidden = true;
      $("model-choose").hidden = false;
      const network = /fetch|network|load failed/i.test(error.message);
      showError(
        $("model-error"),
        network
          ? "The download was interrupted. Check your connection and start it again. Finished parts are kept."
          : key === "standard"
            ? "The model couldn't start on this device, probably because of low memory. Close other tabs or choose Light."
            : "The model couldn't start on this device. Close other tabs and try again, or use a computer.",
      );
    },
  );
}

const timeText = (seconds) =>
  seconds < 90 ? `about ${Math.max(5, Math.ceil(seconds / 5) * 5)} seconds` : `about ${Math.round(seconds / 60)} minutes`;

$("model-start").onclick = () => loadModel(chosen());

// --- Asking ---

function showSuggestions(questions) {
  $("suggestions").replaceChildren(
    ...questions.map((question) => {
      const item = document.createElement("li");
      const button = Object.assign(document.createElement("button"), { type: "button", textContent: question });
      button.onclick = () => askQuestion(question);
      item.append(button);
      return item;
    }),
  );
}

$("form").onsubmit = (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question) askQuestion(question);
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function passageView(passage, sentence) {
  const figure = element("figure", "source");
  figure.append(element("figcaption", "", passage.place ? `${passage.source}, ${passage.place}` : passage.source));
  const quote = element("blockquote");
  // The heading is already in the caption.
  const heading = passage.place.split(", ").at(-1);
  const text = passage.text.startsWith(`${heading}\n`) ? passage.text.slice(heading.length + 1) : passage.text;
  const at = sentence ? text.indexOf(sentence) : -1;
  if (at < 0) quote.textContent = text;
  else quote.append(text.slice(0, at), element("mark", "", sentence), text.slice(at + sentence.length));
  figure.append(quote);
  return figure;
}

function otherPassages(summary, passages) {
  const details = element("details");
  details.append(element("summary", "", summary), ...passages.map((p) => passageView(p)));
  return details;
}

const WAITING = {
  none: "Download the model to get a written answer. This passage is the closest match:",
  loading: "Your answer will appear here when the model is ready. Meanwhile, this passage is the closest match:",
  unavailable: "This passage is the closest match:",
};

async function askQuestion(question) {
  if ($("submit").disabled) return;
  $("question").value = "";
  const article = element("article");
  const answer = element("p", "answer waiting", "Searching your data");
  const evidence = element("div");
  article.append(element("h3", "", question), answer, evidence);
  $("answers").prepend(article);

  const version = indexVersion;
  try {
    await indexing;
    if (version !== indexVersion) return; // the visitor switched data, which cleared the answers
    if (modelState !== "ready") {
      const [best, ...rest] = await run("search", { question });
      const explainWait = () => (answer.textContent = WAITING[modelState]);
      explainWait();
      evidence.replaceChildren(passageView(best, keySentence(best.text, question, "")));
      if (rest.length) evidence.append(otherPassages("Other close passages", rest));
      if (modelState === "unavailable") return;
      while (modelState !== "ready") {
        if (modelState === "loading") await modelReady.catch(() => {});
        else await new Promise((resolve) => $("model-start").addEventListener("click", resolve, { once: true }));
        explainWait();
      }
      if (version !== indexVersion) return article.remove();
    }

    answer.textContent = "Reading the best passages";
    const result = await run("ask", { question }, ({ text }) => {
      answer.classList.remove("waiting");
      answer.textContent = text;
    });
    answer.classList.remove("waiting");
    answer.textContent = result.answer;
    evidence.className = "fresh";
    const others = result.passages.filter((p) => !result.sources.some((s) => s.text === p.text && s.place === p.place));
    evidence.replaceChildren(
      ...result.sources.map((p) => passageView(p, keySentence(p.text, question, result.answer))),
    );
    if (!result.found) evidence.append(element("p", "note", "Try naming the thing you're looking for, or check the closest passages below."));
    if (others.length) evidence.append(otherPassages(result.found ? "Other passages the model read" : "Closest passages", others));
  } catch (error) {
    console.error(error);
    answer.className = "error";
    answer.textContent = "That question couldn't be answered. Ask it again, or reload the page if it keeps happening.";
  }
}

// --- Start ---

for (const { id, name } of [...SAMPLES, { id: "own", name: "Your own data" }]) {
  const button = Object.assign(document.createElement("button"), { type: "button", textContent: name });
  button.dataset.id = id;
  button.onclick = () => choose(id);
  $("choices").append(button);
}
startWorker();
choose(SAMPLES[0].id);
setUpModelChoice();
