# systemone-bifrost-shim

An OpenAI-compatible front for decision models served by `llama-server`, so they can be registered as a custom OpenAI provider in the [bifrost](https://github.com/maximhq/bifrost) gateway.

Decision models such as [LiquidAI d1](https://huggingface.co/LiquidAI/d1-2B-GGUF) don't generate text. They read a state and typed questions (`noul`, `choice`, `score`) and return calibrated answers in one forward pass, through llama-server's `/v1/systemone` endpoint (llama.cpp b11960 and newer). Gateways and OpenAI clients only speak chat completions, so this shim carries the decision request inside one.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/v1/models` | the configured models |
| `POST` | `/v1/chat/completions` | a decision request in a chat completion (below) |
| `POST` | `/v1/systemone` | the native body, passed through; pick the model with a `model` field |
| `POST` | `/v1/embeddings` | passed through to an `embeddings` model |
| `GET` | `/health` | liveness |

## Asking a decision model through chat completions

Send the decision request as the last user message, as JSON:

```json
{
  "model": "d1-2b",
  "response_format": {"type": "json_object"},
  "messages": [{"role": "user", "content": "{\"state\": \"The prisoner spits and calls the guard a coward.\", \"questions\": {\"speaker\": {\"type\": \"choice\", \"instructions\": \"Who speaks next?\", \"criteria\": {\"Inquisitor\": \"\", \"Servitor\": \"\", \"Guard\": \"\"}}}}"}]
}
```

You can put it in a top-level `systemone` object instead of the message. If the object has no `state`, the text of the system and earlier messages becomes the state.

The assistant message content is the model's answer as JSON, ready for `json.loads`:

```json
{"model": "d1-2b", "answers": {"speaker": {"type": "choice", "choice": "Guard", "probabilities": {"Inquisitor": 0.23, "Servitor": 0.07, "Guard": 0.70}}}}
```

`stream: true` returns the same answer as one chunk. A plain-text message gets a 400 that explains the format.

## Configuration

`config/models.json` maps each public model ID to the llama-server(s) serving it (each llama-server serves one model):

```json
{
  "models": {
    "d1-2b": {"upstream": "http://127.0.0.1:8080"},
    "nomic-embed-text-v1.5": {"upstream": "http://127.0.0.1:8081", "kind": "embeddings"}
  }
}
```

`kind` is `decision` (the default) or `embeddings`.

To spread one model over several llama-servers (one per GPU, say), list them in `upstreams` instead of `upstream`. Each request goes to the server with the fewest requests in flight; a tie goes to one of the tied servers at random, so an idle pool shares its calls evenly. Useful because llama-server answers `/v1/systemone` requests one at a time.

```json
{
  "models": {
    "d1-2b": {"upstreams": ["http://127.0.0.1:8080", "http://127.0.0.1:8082"]}
  }
}
```

### Tiers: fastest cards first

When the servers differ in speed, group them into `tiers`, fastest first, instead of `upstreams`. Tiers fill top down: a request goes to the least busy server of the first tier that has one holding fewer than its `fill_below`, so a slower tier sees only what the faster ones can't take. A tier without `fill_below` takes everything that reaches it. When every tier is at its `fill_below`, the request goes to the least busy server in the whole pool.

```json
{"models": {"d1-2b": {"tiers": [
  {"upstreams": ["http://198.51.100.7:80"], "fill_below": 4},
  {"upstreams": ["http://10.0.0.21:80", "http://10.0.0.22:80"], "fill_below": 4},
  {"upstreams": ["http://127.0.0.1:8080", "http://127.0.0.1:8082"]}
]}}}
```

`prefer_first_below: N` with `upstreams` is the two-tier shorthand: the first upstream alone, filled below N, over the rest.

### Overload and hang-ups

Each upstream holds at most `max_in_flight` requests (per model; default 16, about four slots plus a short queue). When every upstream of a model is full, the shim answers `503` with `Retry-After: 1` at once rather than queueing. Callers should cap their own concurrency below the pool's slot count and back off on 503.

When a caller hangs up, its upstream request is cancelled and llama-server drops the task, so an abandoned call frees its slot immediately instead of holding it until the shim's 120 s timeout.

```json
{"models": {"d1-2b": {"upstreams": ["http://127.0.0.1:8080", "http://127.0.0.1:8082"], "max_in_flight": 8}}}
```

Environment:

| Variable | Default |
|---|---|
| `SHIM_ADDR` | `0.0.0.0:8190` |
| `SHIM_CONFIG` | `./config/models.json` |

## Running the models

```bash
llama-server -m d1-2B-Q8_0.gguf --mmproj mmproj-d1-2B-Q8_0.gguf -ngl 99 -c 4096 -b 4096 -ub 4096 --port 8080
llama-server -m nomic-embed-text-v1.5.Q8_0.gguf --embedding --pooling mean -ngl 99 -c 8192 -b 2048 -ub 2048 --port 8081
```

A question is read in one batch, so `-b` and `-ub` must hold the whole state. On a 4 GB GTX 970 (Vulkan build) the two together use about 3.2 GB.

### strands-decider v2 (`strands/`)

strands-decider v2 has no llama.cpp decision type. Its Gemma4 torso converts to GGUF as a plain Gemma4 model: convert from a folder without `decision_config.json` and `readout.safetensors`, or the converter takes it for a Qwen-based decider. `strands/strands_adapter.py` serves `/v1/systemone` in the same shape llama.cpp does. It renders the request with `strands_decider.core`, reads the last token's hidden state from llama-server, and applies the checkpoint's own readout. Point an upstream at the adapter, one adapter per llama-server:

```bash
llama-server -m strands-e2b-v2-Q8_0.gguf -ngl 99 -np 1 -c 1024 -b 1024 -ub 1024 \
  --embeddings --pooling last --embd-normalize -1 \
  --override-kv gemma4.attention.causal=bool:false --port 8083
pip install --no-deps strands-decider==0.4.0 && pip install -r strands/requirements.txt   # no torch
python strands/strands_adapter.py --checkpoint strands-decider-e2b-v2 --llama http://127.0.0.1:8083 --port 8084
python strands/golden_check.py http://127.0.0.1:8084     # health gate: exit 0 when the golden request answers right
```

- **Attention:** the model was trained with a prefix-bidirectional mask that llama.cpp can't express. Non-causal attention tracks the torch engine (93.3 vs 93.0 balanced on a 154-part RPG set); causal attention scores worse (90.1).
- **Batch size:** non-causal attention needs the whole prompt in one ubatch, so `-ub` must cover the longest state plus question.
- **Memory and speed:** Q8_0 takes about 2.9 GB of GPU memory at `-ub 512`.
- **Answers:** a choice's `confidence` and a score's value (the expected level, not the top level's index) differ in meaning from d1's.
- **Questions:** every choice needs at least two options.

## Build

Standard library only. A version tag builds a static linux/amd64 binary and attaches it to the release (`.github/workflows/release.yml`).

```bash
CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o systemone-bifrost-shim .
```

## License

AGPL-3.0-or-later.
