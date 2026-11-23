"""Serve the repository's pinned Qwen checkpoint on loopback for offline comparison."""
import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from uuid import uuid4

from tool_calling_lab.protocol import encode_json, parse_model_actions


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--cache", default="~/artifacts/tool-calling-lab/hf/hub")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--precision", choices=("float32", "int8"), default="float32")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    cache = str(Path(args.cache).expanduser())
    torch.set_num_threads(args.threads)
    opts = dict(revision=cfg["revision"], cache_dir=cache, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **opts)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.float32, **opts).eval()
    # Dynamic int8 linear layers keep CPU decoding practical on AVX2/AVX512.
    if args.precision == "int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    model_info = {"model": cfg["model_id"], "model_revision": cfg["revision"],
                  "precision": args.precision, "device": model.device.type}

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/cpu-model-info":
                self.send_json(model_info)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 2**20:
                    raise ValueError("Invalid request length")
                req = json.loads(self.rfile.read(size))
                if req["model"] != cfg["model_id"] or req.get("stream"):
                    raise ValueError("Unsupported model or streaming request")
                messages = deepcopy(req["messages"])
                for msg in messages:
                    for call in msg.get("tool_calls", []):
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                ids = tokenizer.apply_chat_template(messages, tools=req.get("tools"), tokenize=True,
                                                     add_generation_prompt=True, return_tensors="pt")
                limit = min(req["max_tokens"], cfg["max_new_tokens"])
                if ids.shape[1] + limit > cfg["max_length"]:
                    raise ValueError("Context limit exceeded")
                with torch.inference_mode():
                    output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=limit,
                                            do_sample=False, temperature=None, top_p=None, top_k=None,
                                            pad_token_id=tokenizer.eos_token_id)
                raw = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
                message = {"role": "assistant", "content": raw}
                if "tools" in req and raw.lstrip().startswith("<tool_call>"):
                    try:
                        actions = parse_model_actions(raw, "native_multi")
                    except (ValueError, TypeError):
                        pass  # Keep malformed model text as generated.
                    else:
                        message = {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "call_" + uuid4().hex, "type": "function", "function": {
                                "name": a["tool"], "arguments": encode_json(a["arguments"])}} for a in actions]}
                self.send_json({"choices": [{"message": message}]})
            except (ValueError, KeyError, TypeError) as exc:
                self.send_error(400, str(exc))

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Serving {cfg['model_id']} at {server.server_address} (CPU {args.precision})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
