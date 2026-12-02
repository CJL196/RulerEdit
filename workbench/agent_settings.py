"""Process-local provider configuration. Never serialize the credential."""

import os
import threading
from dataclasses import dataclass, field
from urllib.parse import urlsplit


def validate_base(value):
    value = value.strip()
    try:
        parsed = urlsplit(value)
        valid = (parsed.scheme in ("http", "https") and parsed.hostname
                 and not parsed.username and not parsed.password
                 and not parsed.query and not parsed.fragment
                 and not any(c.isspace() or ord(c) < 32 for c in value)
                 and "\\" not in value)
        parsed.port
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Use an HTTP(S) base URL without credentials, query parameters or fragments")
    return value.rstrip("/")


@dataclass(frozen=True)
class AgentConfig:
    key: str = field(default="", repr=False)
    base_url: str = ""
    model: str = "gpt-6-astra"

    def public(self):
        return {"configured": bool(self.key and self.base_url and self.model),
                "key_configured": bool(self.key), "base_url": self.base_url,
                "model": self.model, "storage": "backend_memory"}

    def environment(self):
        env = {**os.environ, "OPENAI_API_KEY": self.key,
               "RULER_AGENT_BASE_URL": self.base_url, "OPENAI_BASE_URL": self.base_url,
               "RULER_AGENT_MODEL": self.model, "PYTHONUTF8": "1"}
        env.pop("OPENAI_LOG", None)
        return env


class Settings:
    def __init__(self):
        base = os.environ.get("RULER_AGENT_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "")
        try:
            base = validate_base(base) if base else ""
        except ValueError:
            base = ""
        self._config = AgentConfig(os.environ.get("OPENAI_API_KEY", "").strip(), base,
                                   os.environ.get("RULER_AGENT_MODEL") or "gpt-6-astra")
        self._lock = threading.Lock()

    def snapshot(self):
        with self._lock:
            return self._config

    def update(self, *, key=None, base_url="", model="gpt-6-astra", clear=False):
        with self._lock:
            if clear:
                self._config = AgentConfig()
            else:
                base = validate_base(base_url)
                model = model.strip()
                if not model or len(model) > 200 or any(ord(c) < 32 for c in model):
                    raise ValueError("Provide a model name")
                secret = self._config.key if key is None or key == "" else key.strip()
                if len(secret) > 8192 or any(ord(c) < 32 for c in secret):
                    raise ValueError("Invalid API key")
                if not secret:
                    raise ValueError("Provide an API key")
                self._config = AgentConfig(secret, base, model)
            return self._config.public()
