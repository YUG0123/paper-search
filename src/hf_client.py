"""Free alternative to the Anthropic API: an open model (Qwen2.5-Instruct) run on your own GPU (e.g. Colab).

HFClient copies the small part of the Anthropic client that make_queries.py uses, so the rest of the
code does not care which one it gets.
"""


class _Block:
    def __init__(self, text):
        self.text = text


class _Response:
    def __init__(self, text):
        self.content = [_Block(text)]


def clean_output(text):
    """Small models sometimes add 'Query:' or extra lines. Keep just the query."""
    text = text.strip()
    if not text:
        return ""
    first = text.split("\n")[0].strip()
    if first.lower().startswith("query:"):
        first = first[len("query:"):]
    return first.strip().strip('"').strip("'").strip()


class HFClient:
    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        use_gpu = torch.cuda.is_available()
        if not use_gpu:
            print("Warning: no GPU found - generation will be very slow. In Colab: Runtime > Change runtime type > T4 GPU")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if use_gpu else torch.float32,
            device_map="auto" if use_gpu else None,
        )
        self.messages = self  # so client.messages.create(...) works like the Anthropic client

    def _generate(self, messages, max_tokens):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def create(self, model=None, max_tokens=80, messages=None, **kwargs):
        """Anthropic-style call used for query generation: keeps only the first line."""
        return _Response(clean_output(self._generate(messages, max_tokens)))

    def generate_text(self, prompt, max_tokens=256):
        """Raw multi-sentence output, used for RAG answers and judging."""
        return self._generate([{"role": "user", "content": prompt}], max_tokens).strip()
