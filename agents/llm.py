"""agents/llm.py — Abstracción de proveedor LLM (Ollama Cloud ↔ Gemini).

Permite cambiar el LLM que usan los agentes con una sola variable de entorno
`LLM_PROVIDER` (ollama|gemini), sin tocar la lógica de los agentes. Expone un
cliente con la MISMA interfaz que `ollama.Client` en lo que usan los agentes:

    client.chat(model=..., messages=[{role, content}, ...],
                format="json"|None, options={"temperature": x}, stream=False)

  - sin stream → objeto con `.message.content`
  - con stream → generador de objetos con `.message.content`

Así interpretador/recomendador/grafo no distinguen el proveedor.

Variables de entorno relevantes (.env):
    LLM_PROVIDER       ollama | gemini      (default: ollama)
    # provider=ollama:
    OLLAMA_LLM_MODEL, OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_VERIFY_SSL
    # provider=gemini:
    GEMINI_API_KEY     (obligatoria)
    GEMINI_MODEL       (default: gemini-2.5-flash)
"""

# ╔═══ ÍNDICE DEL ARCHIVO (autogenerado, no editar a mano) ═══
#   Mapa de lo que contiene este archivo. Las líneas (L..) son orientativas.
#   L38   def   provider()
#   L42   def   llm_model()  — Modelo a usar según el proveedor activo.
#   L51   def   _ollama_msg()  — Imita `response.message.content` de ollama.
#   L58   class _GeminiClient()
#     L59   def   __init__()
#     L86   def   _throttle()
#     L96   def   _split()  — Separa mensajes 'system' (→ system_instruction) del resto y ma
#     L111  def   _config()
#     L122  def   chat()
#     L136  def   _generate_with_retry()  — Reintenta ante 5xx/429 transitorios de Gemini ("high demand").
#   L154  def   get_llm_client()  — Devuelve un cliente LLM con interfaz `.chat()` estilo ollama,
# ╚═══ fin del índice ═══

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Iterator

import ollama

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "ollama").strip().lower()


def llm_model() -> str:
    """Modelo a usar según el proveedor activo."""
    if provider() == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return os.getenv("OLLAMA_LLM_MODEL", "qwen3.5")


# ─── Forma de respuesta estilo ollama ───────────────────────────────────────

def _ollama_msg(content: str):
    """Imita `response.message.content` de ollama."""
    return SimpleNamespace(message=SimpleNamespace(content=content))


# ─── Wrapper Gemini con interfaz estilo ollama ──────────────────────────────

class _GeminiClient:
    def __init__(self) -> None:
        from google import genai
        from google.genai import types
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=gemini pero falta GEMINI_API_KEY en .env")
        # Mismo workaround SSL que ollama (bug KB5089549 de esta máquina): si
        # GEMINI_VERIFY_SSL/OLLAMA_VERIFY_SSL = false, no verificar el cert.
        # OJO: google-genai sobrescribe verify=False con su propio contexto SSL,
        # así que hay que pasar un SSLContext sin verificación (truthy) para que
        # lo respete; httpx lo usa tal cual.
        verify = os.getenv("GEMINI_VERIFY_SSL",
                           os.getenv("OLLAMA_VERIFY_SSL", "true")).lower() != "false"
        if verify:
            self._client = genai.Client(api_key=api_key)
        else:
            import ssl
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            http_options = types.HttpOptions(client_args={"verify": ctx})
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        # Throttling opcional: pausa mínima entre llamadas para respetar el
        # límite por minuto del plan gratuito (p. ej. GEMINI_MIN_INTERVAL_S=4).
        self._min_interval = float(os.getenv("GEMINI_MIN_INTERVAL_S", "0"))
        self._last_call = 0.0

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        import time as _t
        espera = self._min_interval - (_t.monotonic() - self._last_call)
        if espera > 0:
            _t.sleep(espera)
        self._last_call = _t.monotonic()

    @staticmethod
    def _split(messages: list[dict]) -> tuple[str, list[dict]]:
        """Separa mensajes 'system' (→ system_instruction) del resto y mapea
        roles ollama→gemini (assistant→model, system fuera)."""
        system_parts: list[str] = []
        contents: list[dict] = []
        for m in messages:
            role = m.get("role")
            text = m.get("content", "") or ""
            if role == "system":
                system_parts.append(text)
            else:
                g_role = "model" if role == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": text}]})
        return "\n\n".join(system_parts), contents

    def _config(self, system: str, options: dict | None, fmt: str | None):
        from google.genai import types
        kwargs: dict[str, Any] = {}
        if system:
            kwargs["system_instruction"] = system
        if options and "temperature" in options:
            kwargs["temperature"] = options["temperature"]
        if fmt == "json":
            kwargs["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**kwargs)

    def chat(self, model: str, messages: list[dict], format: str | None = None,
             options: dict | None = None, stream: bool = False):
        self._throttle()
        system, contents = self._split(messages)
        config = self._config(system, options, format)
        if stream:
            def _gen() -> Iterator[Any]:
                for chunk in self._client.models.generate_content_stream(
                    model=model, contents=contents, config=config):
                    yield _ollama_msg(getattr(chunk, "text", "") or "")
            return _gen()
        resp = self._generate_with_retry(model, contents, config)
        return _ollama_msg(getattr(resp, "text", "") or "")

    def _generate_with_retry(self, model, contents, config, intentos: int = 4):
        """Reintenta ante 5xx/429 transitorios de Gemini ("high demand")."""
        import time as _time
        from google.genai import errors as _gerr
        for i in range(intentos):
            try:
                return self._client.models.generate_content(
                    model=model, contents=contents, config=config)
            except (_gerr.ServerError, _gerr.ClientError) as e:
                code = getattr(e, "code", None)
                if code in (429, 500, 502, 503, 504) and i < intentos - 1:
                    _time.sleep(2 * (i + 1))  # backoff lineal 2,4,6 s
                    continue
                raise


# ─── Factoría ───────────────────────────────────────────────────────────────

def get_llm_client():
    """Devuelve un cliente LLM con interfaz `.chat()` estilo ollama, según
    `LLM_PROVIDER`."""
    if provider() == "gemini":
        return _GeminiClient()
    return ollama.Client(
        host=os.getenv("OLLAMA_BASE_URL", "https://ollama.com"),
        headers={"Authorization": f"Bearer {os.getenv('OLLAMA_API_KEY', '')}"},
        verify=os.getenv("OLLAMA_VERIFY_SSL", "true").lower() != "false",
    )
