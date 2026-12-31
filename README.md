# Ask your data

**Try it: https://pcodes-ask-your-data.static.hf.space**

![Choosing a sample, asking a question, and getting an answer with the source line highlighted](docs/demo.gif)

Add a document, ask a question in plain English, and see the answer with the line it came from. There is nothing to
install and no login. If the data doesn't contain the answer, the app is meant to say so.

This app uses a **pretrained model**: [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), made by the Qwen team at
Alibaba Cloud and released under Apache 2.0. It was not trained for this project. Search uses
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) by BAAI (MIT). Both run through
[Transformers.js](https://huggingface.co/docs/transformers.js) by Hugging Face, with browser-ready model files from the
[onnx-community](https://huggingface.co/onnx-community).

## How it works

1. Your text is split into passages: by heading for documents, by row for CSV files, by page for PDFs.
2. For each question, the app finds the six most relevant passages. It combines search by meaning, which handles
   reworded questions, with search by keyword, which handles names and codes.
3. The model reads those passages and writes an answer, or says it can't find one.
4. The passages that best support the answer are shown below it, with the key line highlighted.

All of this happens in your browser. Your text is never uploaded or saved, and is gone when you close or reload the tab.

### Looking up data is not training

The app **looks up** your data: the model reads the relevant passages each time and never changes. That works straight
away with a new document and lets the app show a source. **Training** changes the model itself. It is slow, can't point
to a source, and is an unreliable way to add facts, but it can change the *style* of answers.

If you want that, there is an optional
[Colab notebook](https://colab.research.google.com/github/PRAVEENCHOURASIA01/mini-gpt-customizer/blob/main/notebooks/fine_tune_lora.ipynb)
that fine-tunes the same model with LoRA. The app doesn't need it.

## Test scores

The 45 main questions cover three fictional documents, so the model can't know the answers beforehand. They were written
and committed before the app was built. Of these, 33 can be answered from the data and 12 can't.

| System | Answerable, correct | Unanswerable, correctly refused |
|---|---|---|
| Old hosted version (n-gram model) | 1/33 (3%) | 0/12 (0%) |
| Old local version (GPT trained from scratch) | 1/33 (3%) | 0/12 (0%) |
| LFM2.5 1.2B | 13/33 (39%) | 12/12 (100%) |
| Qwen3.5 0.8B, the app's **Light** option | 26/33 (79%) | 12/12 (100%) |
| **Qwen3.5 2B, the app's Standard option** | **30/33 (91%)** | **12/12 (100%)** |

The target was 80% on both. Standard meets it; Light just misses. The old versions' one "correct" answer was gibberish
that happened to contain the right number.

| Question type (Standard) | Correct |
|---|---|
| Direct | 12/12 |
| Reworded | 11/12 |
| Needs two passages | 7/9 |

**A document kept back until the end.** The main questions were used to choose the model and fix search, so those
scores may flatter the app. As a check, 12 more questions about a fourth document were run only after everything was final:

| System | Answerable, correct | Unanswerable, correctly refused |
|---|---|---|
| Qwen3.5 2B (Standard) | 8/8 | 3/4 |
| Qwen3.5 0.8B (Light) | 8/8 | 1/4 |

This set is small, but it shows a real weakness: Light often makes up an answer when the data has none.

<details>
<summary>How the scores were made</summary>

- Answers were scored by [`eval/scoring.js`](eval/scoring.js), which looks for the expected facts. The Standard
  model's answers were then read through, and the scorer was made stricter on two questions, which lowered the score.
  No question was changed.
- Runs used an Apple M5 with the same 4-bit model files the web page downloads. The Standard model was also run in a
  browser on both sets and passed and failed the same questions.
- All three models were given the same prompt and passages. LFM2.5 might do better with a prompt written for it.
- The old GPT crashed on the CSV sample because it was smaller than one training batch, so the batch size
  was reduced to let it run.
- Every answer is saved in [`eval/results`](eval/results).

</details>

### Known failures

The first three are the misses from the main set, and the last is from the held-back document. Search found the right
passages for all 41 answerable questions, so these are the model's mistakes.

- **Sums:** asked how much more a £279 tent costs than a £189 one, it said £80, not £90.
- **Lists with exceptions:** it said the coffee machine's portafilter and baskets are dishwasher safe. They aren't.
- **Refusing too often:** asked about bringing a coffee into a study room, it found no answer, though the guide allows
  drinks with lids.
- **Borrowing a nearby fact:** asked the price of hiring a strimmer, it gave the price of a different tool.

## Limits

- **The first visit needs a download:** 1.4 GB for Standard or 470 MB for Light. The browser keeps it for next time.
  Until it's ready, the app shows the best matching passages. In two test runs, the first Standard answer
  came 88 and 106 seconds after starting the download; a slower connection will take longer.
- **Written answers need WebGPU**, which recent versions of Chrome, Edge and Safari have. Without it, the app only finds
  passages.
- **Phones:** the layout is tested at phone size, but the models haven't been tested on a physical phone. Phones start
  with Light, and some may run out of memory.
- **Files:** TXT, Markdown, CSV and PDF, up to 5 MB each, 200,000 characters in total and 2,000 CSV rows. Scanned PDFs
  aren't supported.
- **Whole-table questions**, such as "how many products cost under £50?", don't work reliably, because the model sees
  only six rows at a time.
- It works best in English, and each question is answered on its own, without memory of earlier ones.

### Why it runs in the browser

The alternative was a free Hugging Face Space, checked in December 2026. The free tier no longer hosts apps that run on a CPU, and
the shared-GPU option (ZeroGPU) was refused for this account without a paid plan. It would also limit visitors who
aren't logged in to 2 minutes of GPU time a day. Running in the browser is free, has no quota and keeps data private.
The price is the first download, and less certain support on phones.

## Run it locally

You need [Node.js](https://nodejs.org) 22 or later. The page itself has no build step.

```bash
git clone https://github.com/PRAVEENCHOURASIA01/mini-gpt-customizer.git
cd mini-gpt-customizer
npm install
npm start        # http://localhost:8000
```

```bash
npm test                                                  # data loading, search and the question flow
npm run eval                                              # the main questions, with the real model
npm run eval -- --questions eval/holdout/questions.json   # the held-back document
```

| Folder | Contents |
|---|---|
| `web/` | The whole app. `web/lib/` has document loading, search and answering |
| `eval/` | Test questions, scoring, and every saved answer |
| `tests/` | Automated tests |
| `notebooks/` | The optional LoRA notebook |

`scripts/deploy.sh` publishes `web/` to the Hugging Face Space.

## The earlier version

This project used to train a small GPT from scratch. That code is kept under the tag
[`v1-from-scratch`](https://github.com/PRAVEENCHOURASIA01/mini-gpt-customizer/tree/v1-from-scratch).
