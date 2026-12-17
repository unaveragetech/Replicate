"""Candidate suggesters.

Default brain: the shipped decision model ranking the transform library
— local, instant, no download. Optional extras, never required:
- llama.cpp via llama-cpp-python IF a GGUF model already exists locally
  ($REPLICATE_GGUF path); Replicate never downloads a model.
- OpenAI-compatible endpoint (e.g. TokenBroker) IF env-configured.
Both produce JSON-constrained candidates that go through the exact same
sandbox verification as transform candidates. Keys come from env only.
"""
from __future__ import annotations
import json, os, urllib.request
from .brain import DecisionModel
from .transforms import Candidate, generate_candidates

class BrainSuggester:
    name = "decision-model"
    def __init__(self, model=None): self.model = model or DecisionModel()
    def suggest(self, code: str, history=None):
        ranked = self.model.rank(code, generate_candidates(code))
        return [(pred, cand) for pred, cand in ranked]

def _parse_json_candidate(text, source):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        obj = json.loads(text[start:end])
        code = obj["code"]
        compile(code, "<candidate>", "exec")
        return Candidate(source, code, obj.get("rationale", source), "auto")
    except Exception:
        return None

PROMPT = """Rewrite this Python editable section to run faster with identical semantics.
You may use Copperhead: `import copperhead as cp` and `@cp.jit(engine="auto", optimize="forward")`.
Reply with ONLY JSON: {{"code": "<full replacement code>", "rationale": "<one line>"}}

{code}"""

class LlamaSuggester:
    """Optional local llama.cpp brain — only if a GGUF is already on disk."""
    name = "llama.cpp-local"
    def __init__(self):
        self.path = os.environ.get("REPLICATE_GGUF", "")
    def available(self):
        if not self.path or not os.path.exists(self.path): return False
        try:
            import llama_cpp  # noqa
            return True
        except Exception:
            return False
    def suggest(self, code, history=None):
        if not self.available(): return []
        from llama_cpp import Llama
        llm = Llama(model_path=self.path, n_ctx=4096, verbose=False)
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": PROMPT.format(code=code)}],
            response_format={"type": "json_object"}, temperature=0.2, max_tokens=2048)
        cand = _parse_json_candidate(out["choices"][0]["message"]["content"], self.name)
        return [({"expected_speedup": 0, "risk": 0.5, "score": 0}, cand)] if cand else []

class OpenAISuggester:
    """Optional TokenBroker / OpenAI-compatible suggester, env-configured."""
    name = "openai-compatible"
    def __init__(self):
        self.base = os.environ.get("REPLICATE_LLM_BASE", "")  # e.g. https://tokenbroker.org/v1
        self.key = os.environ.get("REPLICATE_LLM_KEY", "")
        self.model = os.environ.get("REPLICATE_LLM_MODEL", "")
    def available(self): return bool(self.base and self.key and self.model)
    def suggest(self, code, history=None):
        if not self.available(): return []
        req = urllib.request.Request(
            self.base.rstrip("/") + "/chat/completions",
            data=json.dumps({"model": self.model, "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": PROMPT.format(code=code)}]}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        cand = _parse_json_candidate(data["choices"][0]["message"]["content"], self.name)
        return [({"expected_speedup": 0, "risk": 0.5, "score": 0}, cand)] if cand else []

def all_suggesters(model=None):
    return [BrainSuggester(model), LlamaSuggester(), OpenAISuggester()]
