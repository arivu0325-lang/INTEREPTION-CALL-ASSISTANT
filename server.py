"""Zero-dependency local HTTP server & Groq API proxy for the Qwen3 Voice Agent."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
import webbrowser

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8765"))
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
BASE_DIR = Path(__file__).resolve().parent


def load_groq_api_key() -> str:
    """Loads GROQ_API_KEY from environment or local .env file."""
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GROQ_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


class _ThinkStripper:
    """Strips <think>...</think> blocks cleanly across streamed token chunks."""

    def __init__(self) -> None:
        self.in_think = False
        self.pending = ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        buf = self.pending + text
        self.pending = ""
        out = []

        while buf:
            if self.in_think:
                end_idx = buf.lower().find("</think>")
                if end_idx == -1:
                    self.pending = buf[-8:] if len(buf) > 8 else buf
                    return "".join(out)
                buf = buf[end_idx + 8 :]
                self.in_think = False
            else:
                start_idx = buf.lower().find("<think>")
                close_idx = buf.lower().find("</think>")
                if close_idx != -1 and (start_idx == -1 or close_idx < start_idx):
                    out.clear()
                    buf = buf[close_idx + 8 :]
                    continue
                if start_idx == -1:
                    lt = buf.rfind("<")
                    tail = buf[lt:].lower() if lt != -1 else ""
                    if lt != -1 and len(tail) < 9 and (
                        "<think>".startswith(tail) or "</think>".startswith(tail)
                    ):
                        out.append(buf[:lt])
                        self.pending = buf[lt:]
                    else:
                        out.append(buf)
                    break
                out.append(buf[:start_idx])
                buf = buf[start_idx + 7 :]
                self.in_think = True

        return "".join(out)


def _prepare_groq_payload(body: bytes, strip_reasoning_params: bool = False) -> bytes:
    """Prepares a Groq chat/completions payload with <think> blocking defaults."""
    payload = json.loads(body.decode("utf-8"))
    model = str(payload.get("model", "")).lower()

    if strip_reasoning_params:
        payload.pop("reasoning_effort", None)
        payload.pop("reasoning_format", None)
    elif "qwen" in model:
        payload["reasoning_effort"] = "none"
        payload["reasoning_format"] = "hidden"

    stops = list(payload.get("stop") or [])
    for tok in ("<think>", "</think>"):
        if tok not in stops:
            stops.append(tok)
    payload["stop"] = stops
    return json.dumps(payload).encode("utf-8")


class VoiceAgentHandler(BaseHTTPRequestHandler):
    """Serves INDEX.HTML and proxies chat/model requests to Groq API."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        print(f"[server] {self.address_string()} - {format % args}")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html", "/INDEX.HTML"):
            index_file = BASE_DIR / "INDEX.HTML"
            if not index_file.exists():
                self._send_json(404, {"error": "INDEX.HTML not found"})
                return
            content = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/health":
            self._handle_health()
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            self._proxy_groq_chat()
            return
        self._send_json(404, {"error": "Not found"})

    def _groq_headers(self, api_key: str, json_body: bool = False) -> dict:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Qwen3-Voice-Agent/1.0",
            "Accept": "application/json",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _handle_health(self) -> None:
        api_key = load_groq_api_key()
        if not api_key:
            self._send_json(
                200,
                {
                    "proxy": "groq-qwen3-voice-agent",
                    "ok": False,
                    "groq_connected": False,
                    "models": [],
                    "error": "GROQ_API_KEY is missing in .env",
                },
            )
            return

        try:
            req = urllib.request.Request(
                f"{GROQ_BASE_URL}/models",
                headers=self._groq_headers(api_key),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            all_ids = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            chat_models = [
                m
                for m in all_ids
                if not any(
                    skip in m.lower()
                    for skip in ("whisper", "tts", "guard", "safeguard", "embed")
                )
            ]
            self._send_json(
                200,
                {
                    "proxy": "groq-qwen3-voice-agent",
                    "ok": True,
                    "groq_connected": True,
                    "models": chat_models,
                },
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self._send_json(
                200,
                {
                    "proxy": "groq-qwen3-voice-agent",
                    "ok": False,
                    "groq_connected": False,
                    "models": [],
                    "error": f"Groq API HTTP {exc.code}: {err_body}",
                },
            )
        except Exception as exc:
            self._send_json(
                200,
                {
                    "proxy": "groq-qwen3-voice-agent",
                    "ok": False,
                    "groq_connected": False,
                    "models": [],
                    "error": str(exc),
                },
            )

    def _proxy_groq_chat(self) -> None:
        api_key = load_groq_api_key()
        if not api_key:
            self._send_json(
                500, {"error": "GROQ_API_KEY is not configured in .env"}
            )
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"

        try:
            body = _prepare_groq_payload(raw_body, strip_reasoning_params=False)
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
            return

        target_url = f"{GROQ_BASE_URL}/chat/completions"
        req = urllib.request.Request(
            target_url,
            data=body,
            headers=self._groq_headers(api_key, json_body=True),
            method="POST",
        )

        try:
            resp = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as exc:
            err_bytes = exc.read()
            err_text = err_bytes.decode("utf-8", errors="replace")
            # Retry without reasoning_effort/reasoning_format if model rejects them
            if exc.code == 400 and "reasoning_" in err_text:
                try:
                    fallback_body = _prepare_groq_payload(
                        raw_body, strip_reasoning_params=True
                    )
                    retry_req = urllib.request.Request(
                        target_url,
                        data=fallback_body,
                        headers=self._groq_headers(api_key, json_body=True),
                        method="POST",
                    )
                    resp = urllib.request.urlopen(retry_req, timeout=120)
                except urllib.error.HTTPError as retry_exc:
                    retry_bytes = retry_exc.read()
                    self.send_response(retry_exc.code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(retry_bytes)))
                    self._send_cors_headers()
                    self.end_headers()
                    self.wfile.write(retry_bytes)
                    return
                except Exception as retry_exc:
                    self._send_json(502, {"error": f"Groq request failed: {retry_exc}"})
                    return
            else:
                self.send_response(exc.code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(err_bytes)
                return
        except Exception as exc:
            self._send_json(502, {"error": f"Cannot connect to Groq API: {exc}"})
            return

        stripper = _ThinkStripper()
        try:
            with resp:
                self.send_response(resp.status)
                content_type = resp.headers.get(
                    "Content-Type", "text/event-stream; charset=utf-8"
                )
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_cors_headers()
                self.end_headers()

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    filtered = self._filter_sse_line(line, stripper)
                    if filtered:
                        self.wfile.write(filtered)
                        self.wfile.flush()
        except Exception:
            pass

    @staticmethod
    def _filter_sse_line(line: bytes, stripper: _ThinkStripper) -> bytes:
        text = line.decode("utf-8", errors="replace")
        stripped = text.strip()
        if not stripped:
            return line
        if not stripped.startswith("data:"):
            return line
        payload_str = stripped[5:].strip()
        if payload_str == "[DONE]":
            return line
        try:
            obj = json.loads(payload_str)
        except Exception:
            return line

        choices = obj.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta")
                if isinstance(delta, dict):
                    delta.pop("reasoning", None)
                    if isinstance(delta.get("content"), str):
                        delta["content"] = stripper.feed(delta["content"])
                msg = ch.get("message")
                if isinstance(msg, dict):
                    msg.pop("reasoning", None)
                    if isinstance(msg.get("content"), str):
                        msg["content"] = stripper.feed(msg["content"])

        return f"data: {json.dumps(obj)}\n".encode("utf-8")


def main() -> None:
    server = None
    bound_port = PORT
    for candidate in range(PORT, PORT + 16):
        try:
            server = ThreadingHTTPServer((HOST, candidate), VoiceAgentHandler)
            bound_port = candidate
            break
        except OSError:
            continue

    if server is None:
        raise RuntimeError(f"No free port available in range {PORT}-{PORT + 15}")

    url = f"http://{HOST}:{bound_port}"
    print(f"Groq Qwen3 Voice Agent running at {url}")
    if "--open" in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
