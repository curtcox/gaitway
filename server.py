#!/usr/bin/env python3
"""
llm-audio-proxy
===============
A standalone localhost proxy that lets local HTML pages call LLM, STT, and TTS
backends WITHOUT embedding credentials in the page. Keys (for cloud providers)
live only in this server process; local providers need no key. The browser talks
to http://127.0.0.1:8000 with no auth.

Backends
--------
  LLM : OpenAI, Anthropic, Ollama (local), Rapid-MLX (local)
  STT : OpenAI, ElevenLabs, Whisper (local, self-hosted)
  TTS : OpenAI, ElevenLabs, Kokoro (local, Kokoro-FastAPI)

All backends except Anthropic and ElevenLabs speak the OpenAI wire format, so
they are handled by shared "transport" handlers with a configurable base URL.
STT and TTS providers are chosen independently of the LLM provider.

Run
---
  pip install -r requirements.txt
  cp .env.example .env          # add the cloud keys you have; local needs none
  python server.py              # serves UI + API on http://127.0.0.1:8000

See README.md for the full API reference, or open the UI at "/".
"""

import os
import sys
import time
import uuid
import pathlib
from concurrent.futures import ThreadPoolExecutor

import requests
from flask import Flask, request, jsonify, Response, make_response

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def _load_dotenv(path=".env"):
    """Minimal .env loader (KEY=VALUE per line); avoids an extra dependency.
    Does not overwrite variables already present in the environment."""
    p = pathlib.Path(__file__).resolve().parent / path
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("PROXY_PORT", "8000"))
REQUEST_TIMEOUT = float(os.environ.get("PROXY_TIMEOUT", "120"))
ANTHROPIC_VERSION = os.environ.get("ANTHROPIC_VERSION", "2023-06-01")

# Cloud keys
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")

# Cloud base URLs
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
ELEVENLABS_BASE = os.environ.get("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io/v1")

# Local base URLs (defaults are each tool's documented default).
# NOTE: Rapid-MLX and faster-whisper both default to :8000 -- the SAME port as
# this proxy. Run only one thing on :8000 and point the others elsewhere via
# these env vars (or move the proxy with PROXY_PORT).
OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
RAPIDMLX_BASE = os.environ.get("RAPIDMLX_BASE_URL", "http://localhost:8000/v1")
WHISPER_BASE = os.environ.get("WHISPER_BASE_URL", "http://localhost:8000/v1")
KOKORO_BASE = os.environ.get("KOKORO_BASE_URL", "http://localhost:8880/v1")

# --------------------------------------------------------------------------- #
# Provider registry.  PROVIDERS[kind][name] -> dict describing how to call it.
#   transport : "openai_chat" | "anthropic" | "openai_stt" | "elevenlabs_stt"
#               | "openai_tts" | "elevenlabs_tts"
#   base      : API base URL
#   key       : credential to send (dummy string for keyless local servers)
#   requires_key : if True and key is empty -> provider is unavailable
#   local     : informational flag for the UI
# --------------------------------------------------------------------------- #

PROVIDERS = {
    "llm": {
        "openai": {
            "transport": "openai_chat", "base": OPENAI_BASE,
            "key": OPENAI_API_KEY, "requires_key": True, "local": False,
            "default_model": os.environ.get("OPENAI_LLM_MODEL", "gpt-4o"),
            "models": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o3-mini"],
        },
        "anthropic": {
            "transport": "anthropic", "base": ANTHROPIC_BASE,
            "key": ANTHROPIC_API_KEY, "requires_key": True, "local": False,
            "default_model": os.environ.get("ANTHROPIC_LLM_MODEL", "claude-sonnet-4-6"),
            "models": ["claude-sonnet-4-6", "claude-opus-4-8", "claude-haiku-4-5"],
        },
        "ollama": {
            "transport": "openai_chat", "base": OLLAMA_BASE,
            "key": os.environ.get("OLLAMA_API_KEY", "ollama"),  # required by SDKs, ignored
            "requires_key": False, "local": True,
            "default_model": os.environ.get("OLLAMA_LLM_MODEL", "llama3.2"),
            "models": ["llama3.2", "llama3.3", "qwen3", "mistral", "gemma3", "phi4"],
        },
        "rapidmlx": {
            "transport": "openai_chat", "base": RAPIDMLX_BASE,
            "key": os.environ.get("RAPIDMLX_API_KEY", "not-needed"),
            "requires_key": False, "local": True,
            "default_model": os.environ.get("RAPIDMLX_LLM_MODEL", "default"),
            "models": ["default", "qwen3.5-9b", "qwen3.5-4b", "gemma3-27b-4bit"],
        },
    },
    "stt": {
        "openai": {
            "transport": "openai_stt", "base": OPENAI_BASE,
            "key": OPENAI_API_KEY, "requires_key": True, "local": False,
            "default_model": os.environ.get("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
            "models": ["gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"],
        },
        "elevenlabs": {
            "transport": "elevenlabs_stt", "base": ELEVENLABS_BASE,
            "key": ELEVENLABS_API_KEY, "requires_key": True, "local": False,
            # "scribe_v1" is the verified id; set ELEVENLABS_STT_MODEL=scribe_v2 if needed.
            "default_model": os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v1"),
            "models": ["scribe_v1", "scribe_v2"],
        },
        "whisper": {
            "transport": "openai_stt", "base": WHISPER_BASE,
            "key": os.environ.get("WHISPER_API_KEY", "not-needed"),
            "requires_key": False, "local": True,
            "default_model": os.environ.get("WHISPER_STT_MODEL", "whisper-1"),
            "models": ["whisper-1", "Systran/faster-distil-whisper-large-v3",
                       "large-v3-turbo", "medium", "small"],
        },
    },
    "tts": {
        "openai": {
            "transport": "openai_tts", "base": OPENAI_BASE,
            "key": OPENAI_API_KEY, "requires_key": True, "local": False,
            "default_model": os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
            "models": ["gpt-4o-mini-tts", "tts-1", "tts-1-hd"],
            "default_voice": os.environ.get("OPENAI_TTS_VOICE", "alloy"),
            "voices": ["alloy", "echo", "fable", "onyx", "nova", "shimmer", "coral", "sage"],
        },
        "elevenlabs": {
            "transport": "elevenlabs_tts", "base": ELEVENLABS_BASE,
            "key": ELEVENLABS_API_KEY, "requires_key": True, "local": False,
            "default_model": os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_multilingual_v2"),
            "models": ["eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_v3"],
            "default_voice": os.environ.get("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
            "voices": [],  # per-account; paste any voice_id
        },
        "kokoro": {
            "transport": "openai_tts", "base": KOKORO_BASE,
            "key": os.environ.get("KOKORO_API_KEY", "not-needed"),
            "requires_key": False, "local": True,
            "default_model": os.environ.get("KOKORO_TTS_MODEL", "kokoro"),
            "models": ["kokoro"],
            "default_voice": os.environ.get("KOKORO_VOICE", "af_bella"),
            "voices": ["af_bella", "af_heart", "af_sky", "af_nicole",
                       "am_michael", "am_adam", "bf_emma", "bm_george"],
        },
    },
}


class ProviderError(Exception):
    def __init__(self, status, message, detail=None):
        super().__init__(message)
        self.status, self.message, self.detail = status, message, detail


def get_provider(kind, name):
    P = PROVIDERS.get(kind, {}).get(name)
    if P is None:
        valid = ", ".join(PROVIDERS.get(kind, {}).keys())
        raise ProviderError(400, f"Unknown {kind} provider '{name}'. Choose one of: {valid}.")
    return P


def is_available(P):
    return (not P["requires_key"]) or bool(P["key"])


def check_available(P, name):
    if not is_available(P):
        raise ProviderError(
            400, f"No API key configured for '{name}'. "
                 f"Set {name.upper()}_API_KEY in the server environment.")


def auth_headers(P, extra=None):
    h = dict(extra or {})
    if P["key"]:
        h["Authorization"] = f"Bearer {P['key']}"
    return h


# --------------------------------------------------------------------------- #
# Transport handlers
# --------------------------------------------------------------------------- #

def _split_system(messages):
    sys_parts, rest = [], []
    for m in messages:
        if m.get("role") == "system":
            sys_parts.append(m.get("content", ""))
        else:
            rest.append({"role": m["role"], "content": m["content"]})
    return ("\n\n".join(p for p in sys_parts if p), rest)


def t_openai_chat(P, name, model, messages, temperature, max_tokens):
    check_available(P, name)
    body = {"model": model, "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    r = requests.post(f"{P['base']}/chat/completions",
                      headers=auth_headers(P, {"Content-Type": "application/json"}),
                      json=body, timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, f"{name} chat request failed", r.text)
    data = r.json()
    text = data["choices"][0]["message"].get("content") or ""
    return {"text": text, "usage": data.get("usage", {})}


def t_anthropic(P, name, model, messages, temperature, max_tokens):
    check_available(P, name)
    system_text, convo = _split_system(messages)
    body = {"model": model, "max_tokens": max_tokens or 1024, "messages": convo}
    if system_text:
        body["system"] = system_text
    if temperature is not None:
        body["temperature"] = temperature
    r = requests.post(f"{P['base']}/messages",
                      headers={"x-api-key": P["key"],
                               "anthropic-version": ANTHROPIC_VERSION,
                               "Content-Type": "application/json"},
                      json=body, timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, "anthropic messages request failed", r.text)
    data = r.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return {"text": text, "usage": data.get("usage", {})}


def t_openai_stt(P, name, model, filename, audio_bytes, mimetype):
    check_available(P, name)
    r = requests.post(f"{P['base']}/audio/transcriptions",
                      headers=auth_headers(P),
                      files={"file": (filename, audio_bytes, mimetype)},
                      data={"model": model}, timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, f"{name} transcription failed", r.text)
    try:
        return r.json().get("text", "")
    except ValueError:
        return r.text  # some servers return text/plain


def t_elevenlabs_stt(P, name, model, filename, audio_bytes, mimetype):
    check_available(P, name)
    r = requests.post(f"{P['base']}/speech-to-text",
                      headers={"xi-api-key": P["key"]},
                      files={"file": (filename, audio_bytes, mimetype)},
                      data={"model_id": model}, timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, "elevenlabs transcription failed", r.text)
    return r.json().get("text", "")


def t_openai_tts(P, name, model, text, voice):
    check_available(P, name)
    r = requests.post(f"{P['base']}/audio/speech",
                      headers=auth_headers(P, {"Content-Type": "application/json"}),
                      json={"model": model, "input": text, "voice": voice,
                            "response_format": "mp3"},
                      timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, f"{name} speech failed", r.text)
    return r.content


def t_elevenlabs_tts(P, name, model, text, voice_id):
    check_available(P, name)
    r = requests.post(f"{P['base']}/text-to-speech/{voice_id}",
                      headers={"xi-api-key": P["key"], "Content-Type": "application/json"},
                      params={"output_format": "mp3_44100_128"},
                      json={"text": text, "model_id": model}, timeout=REQUEST_TIMEOUT)
    if r.status_code >= 400:
        raise ProviderError(r.status_code, "elevenlabs speech failed", r.text)
    return r.content


# --------------------------------------------------------------------------- #
# Dispatchers
# --------------------------------------------------------------------------- #

def call_llm(name, model, messages, temperature, max_tokens):
    P = get_provider("llm", name)
    model = model or P["default_model"]
    if P["transport"] == "anthropic":
        return t_anthropic(P, name, model, messages, temperature, max_tokens)
    return t_openai_chat(P, name, model, messages, temperature, max_tokens)


def call_stt(name, model, filename, audio_bytes, mimetype):
    P = get_provider("stt", name)
    model = model or P["default_model"]
    if P["transport"] == "elevenlabs_stt":
        return t_elevenlabs_stt(P, name, model, filename, audio_bytes, mimetype)
    return t_openai_stt(P, name, model, filename, audio_bytes, mimetype)


def call_tts(name, model, text, voice):
    P = get_provider("tts", name)
    model = model or P["default_model"]
    voice = voice or P.get("default_voice")
    if P["transport"] == "elevenlabs_tts":
        return t_elevenlabs_tts(P, name, model, text, voice)
    return t_openai_tts(P, name, model, text, voice)


# --------------------------------------------------------------------------- #
# Reachability self-test
# --------------------------------------------------------------------------- #
# Cheap GET probes (no generation, no token cost):
#   OpenAI-compatible (incl. local) -> /models
#   Anthropic                       -> /models (with version header)
#   ElevenLabs                      -> /user
#   Kokoro                          -> /audio/voices
# Status: ok (2xx) | auth (401/403) | up (other HTTP) | down (no response)
#         | no_key (cloud provider with no key configured -- network skipped)

def _probe_path(name, transport):
    if transport.startswith("elevenlabs"):
        return "/user"
    if name == "kokoro":
        return "/audio/voices"
    return "/models"


def _probe_headers(P):
    t = P["transport"]
    if t == "anthropic":
        return {"x-api-key": P["key"], "anthropic-version": ANTHROPIC_VERSION}
    if t.startswith("elevenlabs"):
        return {"xi-api-key": P["key"]}
    return auth_headers(P)  # Bearer if a key is set, else no auth header


def probe_provider(kind, name, P, timeout=4.0):
    base = {"kind": kind, "name": name, "local": P["local"], "base_url": P["base"]}
    if P["requires_key"] and not P["key"]:
        return {**base, "status": "no_key"}
    url = P["base"].rstrip("/") + _probe_path(name, P["transport"])
    t0 = time.time()
    try:
        r = requests.get(url, headers=_probe_headers(P), timeout=timeout)
        ms = int((time.time() - t0) * 1000)
        code = r.status_code
        status = "ok" if 200 <= code < 300 else "auth" if code in (401, 403) else "up"
        return {**base, "status": status, "http": code, "ms": ms}
    except requests.RequestException as e:
        ms = int((time.time() - t0) * 1000)
        return {**base, "status": "down", "detail": type(e).__name__, "ms": ms}


def run_selftest(timeout=4.0):
    tasks = [(k, n, P) for k, group in PROVIDERS.items() for n, P in group.items()]
    results = {}
    with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
        for res in ex.map(lambda t: probe_provider(*t, timeout=timeout), tasks):
            results.setdefault(res["kind"], {})[res["name"]] = res
    return results


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #

app = Flask(__name__)


@app.after_request
def add_cors(resp):
    origin = request.headers.get("Origin", "*")
    resp.headers["Access-Control-Allow-Origin"] = origin
    resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp


@app.route("/<path:_any>", methods=["OPTIONS"])
@app.route("/", methods=["OPTIONS"])
def cors_preflight(_any=None):
    return make_response("", 204)


def err_response(e):
    if isinstance(e, ProviderError):
        payload = {"error": e.message, "status": e.status}
        if e.detail:
            payload["detail"] = e.detail
        return jsonify(payload), e.status
    return jsonify({"error": str(e), "status": 500}), 500


# ---- Health & config ------------------------------------------------------ #

@app.get("/api/health")
def health():
    out = {"status": "ok", "providers": {}}
    for kind, group in PROVIDERS.items():
        out["providers"][kind] = {n: is_available(P) for n, P in group.items()}
    return jsonify(out)


@app.get("/api/config")
def config():
    """Everything the UI needs to build its dropdowns."""
    out = {}
    for kind, group in PROVIDERS.items():
        out[kind] = {}
        for name, P in group.items():
            entry = {
                "available": is_available(P),
                "local": P["local"],
                "requires_key": P["requires_key"],
                "base_url": P["base"],
                "default_model": P["default_model"],
                "models": P["models"],
            }
            if kind == "tts":
                entry["default_voice"] = P.get("default_voice", "")
                entry["voices"] = P.get("voices", [])
            out[kind][name] = entry
    return jsonify({"providers": out})


@app.get("/api/selftest")
def api_selftest():
    """Live reachability probe of every backend (parallel, cheap GETs)."""
    try:
        timeout = float(request.args.get("timeout", "4"))
    except ValueError:
        timeout = 4.0
    return jsonify({"providers": run_selftest(timeout)})


# ---- Custom JSON API ------------------------------------------------------ #

@app.post("/api/chat")
def api_chat():
    try:
        body = request.get_json(force=True, silent=True) or {}
        provider = body.get("provider", "openai")
        messages = body.get("messages")
        if not messages:
            prompt = body.get("prompt")
            if not prompt:
                raise ProviderError(400, "Provide 'messages' (array) or 'prompt' (string).")
            messages = [{"role": "user", "content": prompt}]
        result = call_llm(provider, body.get("model"), messages,
                          body.get("temperature"), body.get("max_tokens"))
        return jsonify({"provider": provider,
                        "model": body.get("model") or get_provider("llm", provider)["default_model"],
                        "text": result["text"], "usage": result["usage"]})
    except Exception as e:
        return err_response(e)


@app.post("/api/stt")
def api_stt():
    try:
        provider = request.form.get("provider", "openai")
        f = request.files.get("audio") or request.files.get("file")
        if f is None:
            raise ProviderError(400, "Attach the recording as multipart field 'audio'.")
        model = request.form.get("model")
        text = call_stt(provider, model, f.filename or "audio.webm",
                        f.read(), f.mimetype or "application/octet-stream")
        return jsonify({"provider": provider,
                        "model": model or get_provider("stt", provider)["default_model"],
                        "text": text})
    except Exception as e:
        return err_response(e)


@app.post("/api/tts")
def api_tts():
    try:
        body = request.get_json(force=True, silent=True) or {}
        provider = body.get("provider", "openai")
        text = body.get("text", "")
        if not text.strip():
            raise ProviderError(400, "Provide non-empty 'text'.")
        audio = call_tts(provider, body.get("model"), text, body.get("voice"))
        return Response(audio, mimetype="audio/mpeg")
    except Exception as e:
        return err_response(e)


# ---- OpenAI-compatible API ------------------------------------------------ #
# Provider is taken from an explicit "provider/model" prefix when present,
# otherwise inferred. For local LLM backends use the prefix, e.g.
# "ollama/llama3.2" or "rapidmlx/default".

def _route_llm(model):
    if "/" in model:
        prefix, _, real = model.partition("/")
        if prefix in PROVIDERS["llm"]:
            return prefix, real
    if model.startswith("claude"):
        return "anthropic", model
    return "openai", model


@app.post("/v1/chat/completions")
def oai_chat():
    try:
        body = request.get_json(force=True, silent=True) or {}
        raw_model = body.get("model", PROVIDERS["llm"]["openai"]["default_model"])
        provider, model = _route_llm(raw_model)
        result = call_llm(provider, model, body.get("messages", []),
                          body.get("temperature"), body.get("max_tokens"))
        u = result["usage"]
        pt = u.get("prompt_tokens", u.get("input_tokens", 0))
        ct = u.get("completion_tokens", u.get("output_tokens", 0))
        return jsonify({
            "id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
            "created": int(time.time()), "model": raw_model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": result["text"]}}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        })
    except Exception as e:
        return err_response(e)


@app.post("/v1/audio/transcriptions")
def oai_transcriptions():
    try:
        model = request.form.get("model", PROVIDERS["stt"]["openai"]["default_model"])
        # explicit form field wins; else prefix; else infer from model id
        provider = request.form.get("provider")
        if not provider:
            if "/" in model and model.split("/", 1)[0] in PROVIDERS["stt"]:
                provider, model = model.split("/", 1)
            elif "scribe" in model.lower():
                provider = "elevenlabs"
            else:
                provider = "openai"
        f = request.files.get("file") or request.files.get("audio")
        if f is None:
            raise ProviderError(400, "Attach audio as multipart field 'file'.")
        text = call_stt(provider, model, f.filename or "audio.webm",
                        f.read(), f.mimetype or "application/octet-stream")
        return jsonify({"text": text})
    except Exception as e:
        return err_response(e)


@app.post("/v1/audio/speech")
def oai_speech():
    try:
        body = request.get_json(force=True, silent=True) or {}
        model = body.get("model", PROVIDERS["tts"]["openai"]["default_model"])
        provider = body.get("provider")
        if not provider:
            ml = model.lower()
            if ml.startswith("eleven"):
                provider = "elevenlabs"
            elif ml.startswith("kokoro"):
                provider = "kokoro"
            else:
                provider = "openai"
        text = body.get("input", "")
        if not text.strip():
            raise ProviderError(400, "Provide non-empty 'input'.")
        audio = call_tts(provider, model, text, body.get("voice"))
        return Response(audio, mimetype="audio/mpeg")
    except Exception as e:
        return err_response(e)


# ---- UI ------------------------------------------------------------------- #

@app.get("/")
def index():
    return Response(UI_HTML, mimetype="text/html")


# --------------------------------------------------------------------------- #
# Embedded validation UI
# --------------------------------------------------------------------------- #

UI_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>LLM / Audio Proxy &mdash; Console</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0d1117; --panel:#141b24; --panel-2:#1b2530; --line:#26323f;
    --ink:#e8edf2; --dim:#8c9bab; --amber:#ffb454; --amber-soft:#3a2e1a;
    --green:#5be3a7; --blue:#6cb6ff; --red:#ff6b6b; --user:#1d2b3a; --bot:#172019;
    --mono:'Space Mono',ui-monospace,monospace; --sans:'Sora',system-ui,sans-serif;
  }
  *{box-sizing:border-box}
  html,body{margin:0;height:100%}
  body{
    background:radial-gradient(1200px 500px at 85% -10%, #18222e 0%, transparent 60%),var(--bg);
    color:var(--ink); font-family:var(--sans); font-weight:300;
    display:flex; flex-direction:column; min-height:100vh;
  }
  header{border-bottom:1px solid var(--line); padding:16px 26px; display:flex; align-items:center; gap:20px; flex-wrap:wrap}
  .logo{font-family:var(--mono); font-weight:700; letter-spacing:-.5px; font-size:18px; white-space:nowrap}
  .logo b{color:var(--amber)}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--dim);display:inline-block;margin-right:6px;vertical-align:middle}
  .dot.on{background:var(--green);box-shadow:0 0 8px var(--green)}
  .dot.off{background:#3a3030}
  .dot.local{background:var(--blue);box-shadow:0 0 8px var(--blue)}
  .dot.warn{background:var(--amber);box-shadow:0 0 8px var(--amber)}
  .dot.down{background:var(--red);box-shadow:0 0 8px var(--red)}
  .dot.checking{background:var(--dim);animation:blink 1s infinite}
  @keyframes blink{50%{opacity:.3}}
  .recheck{background:var(--panel-2);color:var(--ink);border:1px solid var(--line);width:28px;height:28px;border-radius:7px;font-size:14px;line-height:1}
  .recheck:hover{border-color:var(--amber)}
  .status{font-family:var(--mono); font-size:12px; color:var(--dim); display:flex; gap:14px; flex-wrap:wrap}
  .status span{white-space:nowrap}
  .legend{font-family:var(--mono);font-size:10px;color:var(--dim);margin-left:auto}
  main{flex:1; display:grid; grid-template-columns:330px 1fr; min-height:0}
  @media (max-width:880px){ main{grid-template-columns:1fr} .controls{border-right:none;border-bottom:1px solid var(--line)} }
  .controls{border-right:1px solid var(--line); padding:22px; overflow-y:auto; background:linear-gradient(180deg,var(--panel),transparent 400px)}
  .controls h2{font-family:var(--mono); font-size:11px; letter-spacing:2px; text-transform:uppercase; color:var(--amber); margin:0 0 14px; font-weight:700}
  .field{margin-bottom:16px}
  label{display:block; font-size:12px; color:var(--dim); margin-bottom:5px; font-family:var(--mono)}
  select,input[type=text],input[type=number]{width:100%; background:var(--panel-2); color:var(--ink); border:1px solid var(--line); border-radius:8px; padding:9px 11px; font-family:var(--sans); font-size:14px}
  select:focus,input:focus{outline:none;border-color:var(--amber)}
  select:disabled{opacity:.4}
  .row{display:flex; gap:10px} .row>*{flex:1}
  .toggle{display:flex;align-items:center;gap:10px;cursor:pointer;font-size:14px;color:var(--ink)}
  .toggle input{appearance:none;width:40px;height:22px;background:var(--panel-2);border:1px solid var(--line);border-radius:20px;position:relative;cursor:pointer;transition:.2s}
  .toggle input:checked{background:var(--amber-soft);border-color:var(--amber)}
  .toggle input::after{content:"";position:absolute;top:2px;left:2px;width:16px;height:16px;border-radius:50%;background:var(--dim);transition:.2s}
  .toggle input:checked::after{left:20px;background:var(--amber)}
  .hint{font-size:11px;color:var(--dim);margin-top:6px;line-height:1.5}
  .endpoint{font-size:10px;color:var(--blue);font-family:var(--mono);margin-top:5px;word-break:break-all}
  .stage{display:flex; flex-direction:column; min-height:0}
  .transcript{flex:1; overflow-y:auto; padding:26px; display:flex; flex-direction:column; gap:16px}
  .msg{max-width:720px; padding:14px 16px; border-radius:12px; font-size:15px; line-height:1.55; white-space:pre-wrap; word-wrap:break-word}
  .msg .who{font-family:var(--mono); font-size:10px; letter-spacing:1.5px; text-transform:uppercase; color:var(--dim); margin-bottom:7px; display:flex; gap:8px; align-items:center}
  .msg.user{align-self:flex-end; background:var(--user); border:1px solid var(--line); border-bottom-right-radius:3px}
  .msg.user .who{color:#7fb2e0}
  .msg.bot{align-self:flex-start; background:var(--bot); border:1px solid var(--line); border-bottom-left-radius:3px}
  .msg.bot .who{color:var(--green)}
  .msg.err{align-self:flex-start;background:#241718;border:1px solid #4a2626}
  .msg.err .who{color:var(--red)}
  .tag{font-size:9px;background:var(--panel-2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;color:var(--dim)}
  .empty{margin:auto;text-align:center;color:var(--dim);font-family:var(--mono);font-size:13px;line-height:2}
  .composer{border-top:1px solid var(--line); padding:16px 26px; display:flex; gap:12px; align-items:flex-end; background:var(--panel)}
  textarea{flex:1; resize:none; min-height:48px; max-height:160px; background:var(--panel-2); border:1px solid var(--line); border-radius:10px; color:var(--ink); padding:13px 14px; font-family:var(--sans); font-size:15px; line-height:1.4}
  textarea:focus{outline:none;border-color:var(--amber)}
  button{font-family:var(--mono); font-weight:700; cursor:pointer; border:none; border-radius:10px; transition:.15s; font-size:13px}
  button:disabled{opacity:.45;cursor:not-allowed}
  .send{background:var(--amber); color:#1a1205; padding:0 22px; height:48px; letter-spacing:.5px}
  .send:hover:not(:disabled){filter:brightness(1.1)}
  .mic{width:48px;height:48px;background:var(--panel-2);color:var(--ink);border:1px solid var(--line);font-size:18px;display:flex;align-items:center;justify-content:center;border-radius:10px}
  .mic:hover:not(:disabled){border-color:var(--amber)}
  .mic.rec{background:var(--red);color:#fff;border-color:var(--red);animation:pulse 1.2s infinite}
  @keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(255,107,107,.5)}50%{box-shadow:0 0 0 8px rgba(255,107,107,0)}}
  details.api{margin-top:8px}
  details.api summary{font-family:var(--mono);font-size:11px;color:var(--amber);cursor:pointer;letter-spacing:1px}
  .spin{display:inline-block;width:11px;height:11px;border:2px solid var(--line);border-top-color:var(--amber);border-radius:50%;animation:rot .7s linear infinite}
  @keyframes rot{to{transform:rotate(360deg)}}
  code{font-family:var(--mono);font-size:11px;color:var(--ink)}
</style>
</head>
<body>
<header>
  <div class="logo"><b>&#9632;</b> llm&middot;audio<b>/</b>proxy</div>
  <div class="status" id="status"></div>
  <div class="legend">&#9679; cloud&nbsp;&nbsp;<span style="color:var(--blue)">&#9679;</span> local &nbsp;<button class="recheck" id="recheck" title="Re-check backends">&#8635;</button></div>
</header>
<main>
  <section class="controls">
    <h2>LLM</h2>
    <div class="field"><label>Provider</label><select id="llmProvider"></select><div class="endpoint" id="llmEndpoint"></div></div>
    <div class="field"><label>Model</label><select id="llmModel"></select></div>
    <div class="row">
      <div class="field"><label>Temp</label><input id="temp" type="number" step="0.1" min="0" max="2" value="0.7"></div>
      <div class="field"><label>Max tokens</label><input id="maxTokens" type="number" min="1" value="1024"></div>
    </div>

    <h2 style="margin-top:8px">Speech &mdash; in</h2>
    <div class="field"><label>STT provider</label><select id="sttProvider"></select><div class="endpoint" id="sttEndpoint"></div></div>
    <div class="field"><label>STT model</label><select id="sttModel"></select></div>

    <h2 style="margin-top:8px">Speech &mdash; out</h2>
    <div class="field"><label class="toggle"><input type="checkbox" id="speak"> Speak responses</label></div>
    <div class="field"><label>TTS provider</label><select id="ttsProvider"></select><div class="endpoint" id="ttsEndpoint"></div></div>
    <div class="field"><label>TTS model</label><select id="ttsModel"></select></div>
    <div class="field"><label>Voice / voice_id</label><input id="ttsVoice" type="text" placeholder="voice id or name">
      <div class="hint">OpenAI: alloy, nova&hellip; &middot; Kokoro: af_bella&hellip; &middot; ElevenLabs: a voice_id.</div>
    </div>
    <details class="api"><summary>API reference</summary>
      <div class="hint" style="margin-top:10px">
        Custom JSON (no page credentials):<br>
        <code>POST /api/chat</code> &middot; <code>/api/stt</code> &middot; <code>/api/tts</code><br><br>
        OpenAI-compatible:<br>
        <code>POST /v1/chat/completions</code><br>
        <code>POST /v1/audio/transcriptions</code><br>
        <code>POST /v1/audio/speech</code><br>
        <span class="hint">For local LLMs here, prefix the model: <code>ollama/llama3.2</code></span><br><br>
        <code>GET /api/health</code> &middot; <code>/api/config</code><br>
        See README.md for shapes.
      </div>
    </details>
  </section>

  <section class="stage">
    <div class="transcript" id="transcript">
      <div class="empty" id="empty">type a prompt &mdash; or hold the mic.<br>every prompt sent to the LLM is shown here.</div>
    </div>
    <div class="composer">
      <button class="mic" id="micBtn" title="Record">&#127908;</button>
      <textarea id="input" placeholder="Type a prompt, or use the mic&hellip; (Enter to send, Shift+Enter for newline)"></textarea>
      <button class="send" id="sendBtn">SEND</button>
    </div>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const transcript = $('transcript');
let CFG = null, history = [];
let recorder = null, chunks = [], recording = false;

// providers shown as status dots: [name, kind-to-read-from]
const STATUS = [
  ['openai','llm','OpenAI'], ['anthropic','llm','Anthropic'],
  ['elevenlabs','tts','ElevenLabs'], ['ollama','llm','Ollama'],
  ['rapidmlx','llm','Rapid-MLX'], ['kokoro','tts','Kokoro'], ['whisper','stt','Whisper']
];

async function boot(){
  CFG = (await (await fetch('/api/config')).json()).providers;
  renderStatus();
  bindKind('llm','llmProvider','llmModel','llmEndpoint');
  bindKind('stt','sttProvider','sttModel','sttEndpoint');
  bindKind('tts','ttsProvider','ttsModel','ttsEndpoint', setVoice);
  $('recheck').onclick = refreshStatus;
  refreshStatus();
}

function renderStatus(live){
  const el = $('status'); el.innerHTML='';
  STATUS.forEach(([name,kind,label])=>{
    const p = CFG[kind][name]; if(!p) return;
    let cls, title=p.base_url;
    if(live){
      const r = (live[kind]||{})[name] || {status:'down'};
      cls = r.status==='ok' ? 'on'
          : (r.status==='up' || r.status==='auth') ? 'warn'
          : r.status==='no_key' ? 'off' : 'down';
      title = `${label} \u00b7 ${r.status}${r.http?(' '+r.http):''}${r.ms!=null?(' '+r.ms+'ms'):''} \u00b7 ${p.base_url}`;
    } else {
      cls = p.local ? 'local' : (p.available ? 'on' : 'off');
    }
    const s = document.createElement('span');
    s.title = title;
    s.innerHTML = `<i class="dot ${cls}"></i>${label}`;
    el.appendChild(s);
  });
}
async function refreshStatus(){
  document.querySelectorAll('#status .dot').forEach(d=>d.className='dot checking');
  try{
    const live = (await (await fetch('/api/selftest')).json()).providers;
    renderStatus(live);
  }catch(e){ renderStatus(); }
}

function bindKind(kind, provSel, modelSel, epEl, after){
  const group = CFG[kind];
  const sel = $(provSel); sel.innerHTML='';
  Object.keys(group).forEach(name=>{
    const p = group[name];
    const o = document.createElement('option');
    o.value = name;
    o.textContent = name + (p.local ? '  (local)' : (p.available ? '' : '  (no key)'));
    if(!p.local && !p.available) o.disabled = true;
    sel.appendChild(o);
  });
  const firstOk = Object.keys(group).find(n => group[n].local || group[n].available);
  if(firstOk) sel.value = firstOk;
  const refresh = ()=>{ fillModels(kind, provSel, modelSel); showEndpoint(kind, provSel, epEl); if(after) after(); };
  sel.onchange = refresh;
  if(modelSel) $(modelSel).onchange = ()=>{ if(after) after(); };
  refresh();
}
function fillModels(kind, provSel, modelSel){
  if(!modelSel) return;
  const p = CFG[kind][$(provSel).value] || {};
  const sel = $(modelSel); sel.innerHTML='';
  (p.models||[]).forEach(m=>{ const o=document.createElement('option'); o.value=m; o.textContent=m; sel.appendChild(o); });
  if(p.default_model) sel.value = p.default_model;
}
function showEndpoint(kind, provSel, epEl){
  const p = CFG[kind][$(provSel).value] || {};
  $(epEl).textContent = p.local ? ('local &rarr; ' + p.base_url).replace('&rarr;','\u2192') : '';
}
function setVoice(){
  const p = CFG.tts[$('ttsProvider').value] || {};
  $('ttsVoice').value = p.default_voice || '';
}

// transcript helpers
function clearEmpty(){ const e=$('empty'); if(e) e.remove(); }
function addMsg(role, text, tag){
  clearEmpty();
  const div=document.createElement('div'); div.className='msg '+role;
  const who=document.createElement('div'); who.className='who';
  who.textContent = role==='user'?'you':(role==='err'?'error':'assistant');
  if(tag){ const t=document.createElement('span'); t.className='tag'; t.textContent=tag; who.appendChild(t); }
  const body=document.createElement('div'); body.textContent=text;
  div.appendChild(who); div.appendChild(body); transcript.appendChild(div);
  transcript.scrollTop=transcript.scrollHeight; return body;
}
function addPending(role, tag){
  clearEmpty();
  const div=document.createElement('div'); div.className='msg '+role;
  const who=document.createElement('div'); who.className='who';
  who.textContent = role==='bot'?'assistant':'you';
  if(tag){ const t=document.createElement('span'); t.className='tag'; t.textContent=tag; who.appendChild(t); }
  const body=document.createElement('div'); body.innerHTML='<span class="spin"></span>';
  div.appendChild(who); div.appendChild(body); transcript.appendChild(div);
  transcript.scrollTop=transcript.scrollHeight; return body;
}

async function sendPromptText(text){
  if(!text.trim()) return;
  addMsg('user', text);                       // ALWAYS show the text sent to the LLM
  history.push({role:'user', content:text});
  const provider=$('llmProvider').value, model=$('llmModel').value;
  const pending=addPending('bot', provider+' / '+model);
  try{
    const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({provider, model, messages:history,
        temperature:parseFloat($('temp').value), max_tokens:parseInt($('maxTokens').value)||1024})});
    const data=await res.json();
    if(!res.ok){ const b=pending.parentElement; b.className='msg err'; b.querySelector('.who').textContent='error';
      pending.textContent=(data.error||'request failed')+(data.detail?('\n\n'+data.detail):''); return; }
    pending.textContent=data.text;
    history.push({role:'assistant', content:data.text});
    if($('speak').checked) speak(data.text);
  }catch(e){ pending.parentElement.className='msg err'; pending.textContent='Network error: '+e.message; }
}

async function speak(text){
  try{
    const res=await fetch('/api/tts',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({provider:$('ttsProvider').value, model:$('ttsModel').value, voice:$('ttsVoice').value, text})});
    if(!res.ok){ const d=await res.json().catch(()=>({})); addMsg('err','TTS failed: '+(d.error||res.status),'tts'); return; }
    new Audio(URL.createObjectURL(await res.blob())).play();
  }catch(e){ addMsg('err','TTS error: '+e.message,'tts'); }
}

async function toggleMic(){
  if(recording){ recorder.stop(); return; }
  if(!navigator.mediaDevices){ addMsg('err','Microphone not available in this context.','stt'); return; }
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    recorder=new MediaRecorder(stream); chunks=[];
    recorder.ondataavailable=e=>{ if(e.data.size) chunks.push(e.data); };
    recorder.onstop=async()=>{ stream.getTracks().forEach(t=>t.stop()); $('micBtn').classList.remove('rec'); recording=false;
      await transcribe(new Blob(chunks,{type:recorder.mimeType||'audio/webm'})); };
    recorder.start(); recording=true; $('micBtn').classList.add('rec');
  }catch(e){ addMsg('err','Mic error: '+e.message,'stt'); }
}
async function transcribe(blob){
  const pending=addPending('user','transcribing\u2026');
  try{
    const fd=new FormData();
    fd.append('provider',$('sttProvider').value); fd.append('model',$('sttModel').value);
    fd.append('audio', blob, 'recording.webm');
    const res=await fetch('/api/stt',{method:'POST', body:fd});
    const data=await res.json();
    if(!res.ok){ pending.parentElement.className='msg err'; pending.textContent='STT failed: '+(data.error||res.status)+(data.detail?('\n\n'+data.detail):''); return; }
    pending.parentElement.remove();
    await sendPromptText(data.text || '(empty transcription)');
  }catch(e){ pending.parentElement.className='msg err'; pending.textContent='STT error: '+e.message; }
}

$('sendBtn').onclick=()=>{ const v=$('input').value; $('input').value=''; sendPromptText(v); };
$('input').addEventListener('keydown',e=>{ if(e.key==='Enter' && !e.shiftKey){ e.preventDefault(); $('sendBtn').click(); } });
$('micBtn').onclick=toggleMic;
boot();
</script>
</body>
</html>'''


# --------------------------------------------------------------------------- #

def _print_selftest(timeout=4.0):
    """Run probes, print an aligned report, return exit code.
    Exit 1 only if a CLOUD provider that has a key is unreachable or rejects it;
    local-down and no-key are informational (exit 0)."""
    results = run_selftest(timeout)
    glyph = {"ok": "ok  ", "auth": "auth", "up": "up  ", "down": "DOWN", "no_key": "----"}
    print(f"  llm-audio-proxy self-test  (timeout {timeout:g}s)\n")
    print(f"  {'kind':<4} {'provider':<11} {'where':<6} {'status':<5} {'http':<5} {'ms':>6}  endpoint")
    print("  " + "-" * 78)
    fail = 0
    for kind in ("llm", "stt", "tts"):
        for name, r in results.get(kind, {}).items():
            where = "local" if r["local"] else "cloud"
            http = str(r.get("http", "")) or ("" if r["status"] != "down" else r.get("detail", ""))
            print(f"  {kind:<4} {name:<11} {where:<6} {glyph[r['status']]:<5} "
                  f"{http:<5} {r.get('ms',''):>6}  {r['base_url']}")
            if (not r["local"]) and r["status"] in ("down", "auth"):
                fail += 1
    print()
    if fail:
        print(f"  {fail} cloud provider(s) unreachable or rejecting credentials.")
    else:
        print("  No cloud credential/connectivity problems detected.")
    return 1 if fail else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        t = 4.0
        if "--timeout" in sys.argv:
            try:
                t = float(sys.argv[sys.argv.index("--timeout") + 1])
            except (IndexError, ValueError):
                pass
        sys.exit(_print_selftest(t))

    print(f"  llm-audio-proxy  ->  http://{HOST}:{PORT}")
    for kind, group in PROVIDERS.items():
        for name, P in group.items():
            state = "local " + P["base"] if P["local"] else ("ready" if is_available(P) else "no key")
            print(f"    {kind:<4} {name:<11} {state}")
    print("  (run with --selftest to probe backend reachability)")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
