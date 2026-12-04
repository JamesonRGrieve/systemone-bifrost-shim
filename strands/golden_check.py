# SPDX-License-Identifier: AGPL-3.0-or-later
"""Health gate for a strands-adapter: post golden.json's request and require its expected choices.
usage: golden_check.py http://127.0.0.1:8084 [golden.json]   (exit 0 = pass)"""
import json
import os
import sys
import urllib.request

url = sys.argv[1].rstrip("/")
g = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "golden.json")))
req = urllib.request.Request(url + "/v1/systemone", json.dumps(g["request"]).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as f:
    ans = json.load(f)["answers"]
bad = {k: (ans.get(k) or {}).get("choice") for k, v in g["expect"].items() if (ans.get(k) or {}).get("choice") != v}
print(json.dumps({"ok": not bad, "wrong": bad}))
sys.exit(1 if bad else 0)
