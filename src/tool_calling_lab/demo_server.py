"""Loopback-only, read-only viewer. HTTP requests never start model inference."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import ipaddress
import json
from pathlib import Path
import socket
from urllib.parse import parse_qs, urlsplit

from .demo import catalog, project_summary, reference_demo, report_file, saved_demo


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_server(root="~/artifacts/tool-calling-lab", report_path=None,
                host="127.0.0.1", port=8765, comparison_path=None):
    if not is_loopback(host):
        raise ValueError("Demo viewer must bind to a loopback address")
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid server port")

    comparison = None
    if comparison_path is not None:
        from .comparison import replay_case
        comparison = json.loads(Path(comparison_path).expanduser().read_text())
        ids = comparison["regressed_task_ids"]
        if len(set(ids)) != len(ids) or bool(ids) != bool(comparison["first_regression"]):
            raise ValueError("Invalid comparison regression index")
        extra = comparison.get("additional_regressions", {})
        others = comparison.get("other_live_cases", {})
        if "additional_regressions" in comparison and (set(extra) != set(ids[1:]) or set(others).intersection(ids)):
            raise ValueError("Invalid comparison case index")
        stored = (ids[:1] if comparison["first_regression"] else []) + list(extra) + list(others)
        for task_id in stored:
            replay_case(comparison, task_id)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, payload, content_type="application/json; charset=utf-8"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                requested_host = urlsplit("//" + self.headers.get("Host", "")).hostname
                if not requested_host or not is_loopback(requested_host):
                    self.respond(403, {"error": "Loopback Host required"})
                    return
                parsed = urlsplit(self.path)
                if parsed.scheme or parsed.netloc:
                    raise ValueError("Only local request paths are supported")
                query = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)
                if any(len(values) != 1 or not values[0] or len(values[0]) > 256 for values in query.values()):
                    raise ValueError("Invalid query parameters")
                query = {key: values[0] for key, values in query.items()}
                if parsed.path == "/" and not query:
                    self.respond(200, files("tool_calling_lab").joinpath("static/demo.html").read_bytes(),
                                 "text/html; charset=utf-8")
                    return
                if parsed.path == "/api/comparison" and not query:
                    result = comparison
                elif parsed.path == "/api/catalog" and not query:
                    result = catalog(root)
                elif parsed.path == "/api/summary" and not query:
                    result = project_summary(report_path)
                elif parsed.path == "/api/results/r6" and not query:
                    path = report_file(report_path)
                    result = json.loads(path.read_text()).get("reliability_comparison")
                    if result is None:
                        raise FileNotFoundError("Missing R6 comparison")
                elif parsed.path == "/api/reference" and set(query) <= {"scenario", "variant"}:
                    result = reference_demo(query.get("scenario", "retry"), query.get("variant", "reference"))
                elif parsed.path == "/api/saved" and set(query) == {"run_id", "task_id"}:
                    result = saved_demo(root, query["run_id"], query["task_id"])
                else:
                    self.respond(404, {"error": "Unknown read-only endpoint"})
                    return
                self.respond(200, result)
            except (ValueError, KeyError, StopIteration) as exc:
                self.respond(400, {"error": str(exc) or "Requested evidence is missing or inconsistent"})
            except FileNotFoundError:
                self.respond(404, {"error": "Referenced server artifact is not available"})

        def do_POST(self):
            self.respond(405, {"error": "Read-only viewer: model inference is available only through the supervised CLI"})

        do_PUT = do_DELETE = do_PATCH = do_POST

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

    return Server((host, port), Handler)


def serve_demo(root="~/artifacts/tool-calling-lab", report_path=None,
               host="127.0.0.1", port=8765, comparison_path=None):
    server = make_server(root, report_path, host, port, comparison_path)
    shown_host = f"[{host}]" if ":" in host else host
    print(f"Read-only demo: http://{shown_host}:{server.server_port} — no GPU inference from HTTP", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
