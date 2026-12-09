"""Replaceable model layer. NOOR CORE only talks to this interface."""
import json
import os
import time
import urllib.request
import urllib.error


class ModelError(Exception):
    pass


class ModelProvider:
    name = "base"

    def available(self) -> bool:
        return False

    def generate(self, messages: list) -> str:
        raise NotImplementedError

    def embed(self, texts: list) -> list:
        raise ModelError("this provider does not support embeddings")

    def describe_image(self, image_bytes: bytes, mime: str, prompt: str = "") -> str:
        raise ModelError("this provider does not support images")

    def info(self) -> dict:
        return {"provider": self.name, "available": self.available()}


class NoModelProvider(ModelProvider):
    """No language model connected. Honest default for a fresh install."""
    name = "none"


class OpenAICompatProvider(ModelProvider):
    """Any local server speaking the OpenAI-style API (llama.cpp llama-server, Ollama, LM Studio, vLLM).
    Runs on localhost; no commercial API involved."""
    name = "openai-compatible"
    CACHE_SECONDS = 10

    def __init__(self, base_url, model_name, timeout=120, api_key=None):
        self.api_key = api_key or None
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self._avail = (0.0, False)

    def available(self) -> bool:
        ts, val = self._avail
        if time.time() - ts < self.CACHE_SECONDS:
            return val
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base_url + "/models", headers=self._auth()), timeout=3):
                val = True
        except Exception:
            val = False
        self._avail = (time.time(), val)
        return val

    def _auth(self):
        return {"Authorization": "Bearer " + self.api_key} if self.api_key else {}

    def _post(self, path, payload):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", **self._auth()})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, ValueError, TimeoutError, OSError) as e:
            self._avail = (0.0, False)   # re-check availability next time
            raise ModelError(f"Model server error: {e}")

    def generate(self, messages):
        data = self._post("/chat/completions", {"model": self.model_name, "messages": messages, "stream": False})
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ModelError("Unexpected response from model server")

    def embed(self, texts):
        data = self._post("/embeddings", {"model": self.model_name, "input": texts})
        try:
            return [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
        except (KeyError, TypeError):
            raise ModelError("Unexpected embeddings response")

    def describe_image(self, image_bytes, mime, prompt=""):
        import base64
        uri = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        prompt = prompt or "Describe this image accurately. Transcribe any visible text. Do not guess what you cannot see."
        data = self._post("/chat/completions", {"model": self.model_name, "stream": False, "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": uri}}]}]})
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ModelError("Unexpected response from model server")

    def info(self):
        return {"provider": self.name, "available": self.available(),
                "base_url": self.base_url, "model_name": self.model_name, "api_key_set": bool(self.api_key)}


def _make(m, key_env):
    if m and m.get("provider") == "openai-compatible":
        return OpenAICompatProvider(m["base_url"], m.get("model_name", "local-model"), m.get("timeout_seconds", 120),
                                    m.get("api_key") or os.environ.get(key_env))
    return NoModelProvider()


def provider_from_config(cfg: dict) -> ModelProvider:
    """A model server can be local (phone/PC) or remote (your own GPU server). An API key may be set in
    configuration/local.json or the NOOR_MODEL_API_KEY environment variable, never in settings.json."""
    return _make(cfg.get("model"), "NOOR_MODEL_API_KEY")


def embedder_from_config(cfg: dict):
    """Embeddings are optional and configured separately (a small dedicated embedding model works best)."""
    p = _make(cfg.get("embedding"), "NOOR_EMBED_API_KEY")
    return p if p.name != "none" else None
