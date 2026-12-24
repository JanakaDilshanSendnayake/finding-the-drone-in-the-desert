// CLIP's text side, running in the visitor's browser. Loaded only when someone asks for it.
const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const MODEL = "Xenova/clip-vit-base-patch32"; // the same OpenAI weights as the Python code uses
let ready;

async function start() {
  const { AutoTokenizer, CLIPTextModelWithProjection } = await import(LIBRARY);
  return Promise.all([AutoTokenizer.from_pretrained(MODEL), CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: "q8" })]);
}

/** 512 numbers of unit length describing the text. */
export async function embedText(text) {
  ready ??= start();
  try {
    const [tokenizer, model] = await ready;
    const { text_embeds } = await model(tokenizer([text], { padding: true, truncation: true }));
    const v = Float32Array.from(text_embeds.data), length = Math.hypot(...v);
    return v.map((x) => x / length);
  } catch (e) { ready = undefined; throw e; }
}
