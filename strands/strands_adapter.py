# SPDX-License-Identifier: AGPL-3.0-or-later
"""A /v1/systemone server for a strands-decider v2 checkpoint whose Gemma4 torso runs in llama-server.

strands-decider v2 has no llama.cpp decision type. Its torso converts to GGUF as a plain Gemma4 model, and this
adapter supplies the rest: strands_decider.core renders the request, llama-server returns the final hidden state at
each question's last token, and the checkpoint's own readout (readout.safetensors, soft-cap, temperature) turns it
into the answer. Requests and answers use the System One shape llama.cpp's /v1/systemone uses, so the shim pools
this server like any other upstream.

llama-server, one per GPU:
    llama-server -m strands-e2b-v2-Q8_0.gguf -ngl 99 -np 1 -c 1024 -b 1024 -ub 1024 \\
        --embeddings --pooling last --embd-normalize -1 \\
        --override-kv gemma4.attention.causal=bool:false --host 127.0.0.1 --port 8083

The model was trained under a prefix-bidirectional mask that llama.cpp can't express. Non-causal attention tracks the
torch engine (2026-12-04 bench: 277/282 kind answers the same, 93.3 vs 93.0 balanced); causal attention is worse.
Non-causal attention needs a whole prompt in one ubatch, so -ub must cover the longest state plus question.

The checkpoint folder needs decision_config.json, readout.safetensors, tokenizer.json and tokenizer_config.json.
Dependencies: strands-decider (installed --no-deps), numpy, pydantic, tokenizers, safetensors. No torch.

usage: strands_adapter.py --checkpoint DIR --llama http://127.0.0.1:8083 [--host 127.0.0.1] [--port 8084]
"""
import argparse
import json
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np
from strands_decider.core.config import DecisionConfig
from strands_decider.core.readout import load_readout
from strands_decider.core.request import Request
from strands_decider.core.runtime import evaluate
from strands_decider.core.tokenizer import load_tokenizer

MODEL_NAME = "strands-e2b"


class LlamaBackend:
    """strands_decider's backend contract: forward(state ids, question ids per question) -> one hidden row per question."""

    def __init__(self, url, timeout=120):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as f:
            return json.load(f)

    def healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=5) as f:
                return f.status == 200
        except OSError:
            return False

    def forward(self, state, questions, images=()):
        if images:
            raise ValueError("images are not supported by the GGUF backend")
        rows = []
        for q in questions:
            out = self._post("/embedding", {"content": [int(t) for t in state] + [int(t) for t in q]})
            emb = out[0]["embedding"] if isinstance(out, list) else out["embedding"]
            last = emb[-1] if emb and isinstance(emb[0], list) else emb  # --pooling none returns every token
            rows.append(np.asarray(last, dtype=np.float32))
        return np.stack(rows)


def make_handler(tok, readout, cfg, backend, lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _error(self, code, msg):
            self._send(code, {"error": {"code": code, "message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}})

        def do_GET(self):
            if self.path == "/health":
                if backend.healthy():
                    return self._send(200, {"status": "ok"})
                return self._send(503, {"status": "llama-server unavailable"})
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
            self._error(404, "not found")

        def do_POST(self):
            if self.path != "/v1/systemone":
                return self._error(404, "not found")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                req = Request(**body)
            except Exception as e:  # noqa: BLE001  (bad JSON or a request the schema rejects)
                return self._error(400, str(e)[:1000])
            try:
                with lock:  # llama-server runs one slot (-np 1); requests queue here
                    out = evaluate(req, tok, readout, cfg, backend, model_name=MODEL_NAME)
            except Exception as e:  # noqa: BLE001
                return self._error(502, f"{type(e).__name__}: {str(e)[:500]}")
            self._send(200, out)

        def log_message(self, *a):
            pass

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, help="folder with decision_config.json, readout.safetensors, tokenizer files")
    ap.add_argument("--llama", required=True, help="llama-server base URL")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8084)
    a = ap.parse_args(argv)
    cfg = DecisionConfig.load(f"{a.checkpoint}/decision_config.json")
    tok = load_tokenizer(a.checkpoint)
    readout = load_readout(a.checkpoint)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(tok, readout, cfg, LlamaBackend(a.llama), Lock()))
    print(f"strands-adapter on {a.host}:{a.port} -> {a.llama} ({a.checkpoint})", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
