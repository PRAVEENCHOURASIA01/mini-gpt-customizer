// Load the two pretrained models with Transformers.js. The library is passed in, so the page
// (from a CDN) and the tests (from npm) run exactly the same code.

import { EMBEDDING_MODEL } from "./search.js";

// Download sizes in MB. q4f16 is smaller but needs a graphics chip with 16-bit float support.
export const CHAT_MODELS = {
  standard: { id: "onnx-community/Qwen3.5-2B-ONNX-OPT", name: "Qwen3.5 2B", dtype: "q4f16", sizes: { q4f16: 1384, q4: 1534 } },
  light: { id: "onnx-community/Qwen3.5-0.8B-Text-ONNX", name: "Qwen3.5 0.8B", dtype: "q4f16", sizes: { q4f16: 470, q4: 551 } },
};
export const CHAT_MODEL = CHAT_MODELS.standard;
const MAX_NEW_TOKENS = 200;

export async function loadEmbedder(transformers, options = {}) {
  const extract = await transformers.pipeline("feature-extraction", EMBEDDING_MODEL, { dtype: "q8", ...options });
  return async (texts) => (await extract(texts, { pooling: "cls", normalize: true })).tolist();
}

export async function loadGenerator(transformers, { model: chosen = CHAT_MODEL, ...options } = {}) {
  const { AutoTokenizer, AutoModelForCausalLM, TextStreamer } = transformers;
  const tokenizer = await AutoTokenizer.from_pretrained(chosen.id, options);
  const model = await AutoModelForCausalLM.from_pretrained(chosen.id, { dtype: chosen.dtype, ...options });

  return async function generate(messages, onText = () => {}) {
    const inputs = tokenizer.apply_chat_template(messages, {
      add_generation_prompt: true,
      return_dict: true,
      enable_thinking: false,
    });
    let text = "";
    const streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (piece) => onText((text += piece)),
    });
    await model.generate({ ...inputs, max_new_tokens: MAX_NEW_TOKENS, do_sample: false, streamer });
    return text;
  };
}
