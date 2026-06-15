# llm-audio-proxy

A **standalone localhost proxy** so local HTML pages can use LLM + speech
features **without holding any API credentials**. Cloud keys live only in the
server process; local backends need no key. The browser talks to
`http://127.0.0.1:8000` with no auth.

```
browser ─► this proxy ─► cloud: OpenAI / Anthropic / ElevenLabs
                      └─► local: Ollama, Rapid-MLX, Whisper, Kokoro
```

| Capability | Cloud | Local |
|-----------|-------|-------|
| **LLM** | OpenAI, Anthropic | **Ollama**, **Rapid-MLX** |
| **STT** | OpenAI, ElevenLabs | **Whisper** (faster-whisper / Speaches) |
| **TTS** | OpenAI, ElevenLabs | **Kokoro** (Kokoro-FastAPI) |

STT and TTS are chosen **independently** of the LLM, so audio works with any LLM
(e.g. Anthropic + Whisper + Kokoro). Every backend except Anthropic and
ElevenLabs speaks the OpenAI wire format and is reached at a **configurable base
URL** — so the same code also drives LM Studio, vLLM, etc. if you point an env
var at them.

---

## Setup (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add cloud keys you have; local backends need none
python server.py
```

Open <http://127.0.0.1:8000>. Cloud providers without a key are greyed out;
local backends always appear (you're responsible for having them running). The
header dots show status: green = cloud key present, blue = local (hover for the
base URL), grey = no key.

> **Mic note:** browsers only allow mic capture on `localhost`/`https`. Serving
> from `http://127.0.0.1:8000` satisfies that.

### Running the local backends

| Backend | Start it with | Default endpoint |
|---------|---------------|------------------|
| Ollama | `ollama serve` (then `ollama pull llama3.2`) | `http://localhost:11434/v1` |
| Rapid-MLX | `rapid-mlx serve <model>` | `http://localhost:8000/v1` |
| Whisper | faster-whisper-server / Speaches | `http://localhost:8000/v1` |
| Kokoro | Kokoro-FastAPI (Docker) | `http://localhost:8880/v1` |

> **⚠ Port clash:** Rapid-MLX *and* faster-whisper both default to **:8000 —
> the same port as this proxy.** Run only one thing on :8000 and repoint the
> rest via `RAPIDMLX_BASE_URL` / `WHISPER_BASE_URL` (or move the proxy with
> `PROXY_PORT`). whisper.cpp also works if started with
> `--inference-path /v1/audio/transcriptions`; just set `WHISPER_BASE_URL`.

All endpoints/models/voices are overridable via env — see `.env.example`.

### Reachability self-test

Check that every configured backend is actually up (cheap GET probes — `/models`,
ElevenLabs `/user`, Kokoro `/audio/voices` — no generation, no token cost):

```bash
python server.py --selftest            # prints a table and exits
python server.py --selftest --timeout 2
```

Per-backend status: `ok` (2xx) · `auth` (key rejected, 401/403) · `up`
(answered but probe path unexpected) · `down` (no response) · `----` (cloud
provider with no key, skipped). **Exit code is 1 only if a cloud provider that
has a key is `down` or `auth`** (a real credential/connectivity problem); local
backends not running and missing keys don't fail the check, so it's safe to use
as a CI/preflight gate.

The same probe is exposed at **`GET /api/selftest`**, and the UI's header dots
reflect live status (green ok · amber auth/up · red down · grey no-key). The
**↻** button re-runs the check. Hover any dot for status, HTTP code, latency,
and the endpoint URL.

---

## The UI

- **Type or speak.** Typed prompts send directly; the mic records, sends audio
  to the selected STT backend, and shows the transcript.
- **Every prompt sent to the LLM is shown as a `you` bubble** — typed or spoken.
- **Responses always render as text**, and are **also spoken** when the
  "Speak responses" toggle is on (TTS audio played in the browser).
- Switch LLM / STT / TTS provider, model, and voice independently in the panel.

---

## API reference

### A. Custom JSON API (`/api/*`)

**`POST /api/chat`**
```json
{
  "provider": "openai|anthropic|ollama|rapidmlx",
  "model": "gpt-4o",                 // optional; provider default used otherwise
  "messages": [{"role":"user","content":"Hello"}],
  "prompt": "Hello",                 // shorthand alternative to messages
  "temperature": 0.7,
  "max_tokens": 1024
}
```
→ `{ "provider":"ollama", "model":"llama3.2", "text":"Hi!", "usage":{...} }`

**`POST /api/stt`** (multipart): fields `audio` (file), `provider`
(`openai|elevenlabs|whisper`), optional `model`.
→ `{ "provider":"whisper", "model":"whisper-1", "text":"..." }`

**`POST /api/tts`**
```json
{ "provider":"openai|elevenlabs|kokoro", "text":"Read this",
  "model":"kokoro", "voice":"af_bella" }
```
→ binary `audio/mpeg`. (ElevenLabs `voice` = a voice_id; Kokoro = e.g. `af_bella`.)

**`GET /api/health`** → status + `{kind: {provider: available_bool}}`
**`GET /api/config`** → per-provider `{available, local, base_url, default_model, models, default_voice?, voices?}` (the UI is built from this).
**`GET /api/selftest`** (`?timeout=4`) → live reachability per provider: `{kind: {provider: {status, http?, ms?, local, base_url}}}`.

### B. OpenAI-compatible API (`/v1/*`)

Point OpenAI-style code's `base_url` at `http://127.0.0.1:8000/v1`. The backend
is taken from an explicit `provider/model` prefix when present, else inferred:

- `POST /v1/chat/completions` — `claude*` → Anthropic; `ollama/…` or
  `rapidmlx/…` prefix → that local LLM; otherwise OpenAI.
- `POST /v1/audio/transcriptions` — multipart `file` + `model` (+ optional
  `provider` field); `scribe*` → ElevenLabs, `whisper/…` prefix → local Whisper,
  else OpenAI.
- `POST /v1/audio/speech` — `{model,input,voice}` (+ optional `provider`);
  `eleven*` → ElevenLabs, `kokoro*` → Kokoro, else OpenAI.

```bash
# local Ollama through the proxy
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"ollama/llama3.2","messages":[{"role":"user","content":"Hi"}]}'
```

Errors: `{ "error": "...", "status": <code>, "detail": "<raw provider response>" }`.

---

## Verified vs. inferred

- **Verified against current docs (Jun 2026):** all endpoint paths, auth, and
  request shapes for every backend. OpenAI (`gpt-4o`, `gpt-4o-mini-transcribe`,
  `gpt-4o-mini-tts`/`alloy`); Anthropic `/v1/messages` (`claude-sonnet-4-6`,
  `claude-opus-4-8`, `claude-haiku-4-5`); ElevenLabs TTS/STT; Ollama
  `:11434/v1`; Rapid-MLX `:8000/v1`; Kokoro-FastAPI `:8880/v1/audio/speech`
  (model `kokoro`, voices `af_*`/`am_*`/`bf_*`/`bm_*`); self-hosted Whisper
  OpenAI-compatible `/v1/audio/transcriptions`.
- **Inferred / adjust if needed:** the ElevenLabs STT model id defaults to
  `scribe_v1` (set `scribe_v2` if your account uses it); the Whisper default
  model `whisper-1` is a passthrough that most servers accept but some require a
  concrete model name (e.g. `Systran/faster-distil-whisper-large-v3`) — pick it
  in the dropdown or set `WHISPER_STT_MODEL`. Model lists are convenience
  defaults; any string the backend supports works.

## Security notes

- Cloud keys never reach the browser. Local backends are reached over loopback.
- CORS is permissive (local dev proxy, no credentials exposed to the page). If
  you bind beyond `127.0.0.1`, restrict `Access-Control-Allow-Origin` in
  `add_cors()` and add your own auth.
