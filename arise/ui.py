"""ARISE web UI.

A single-page dark-themed chat interface served by a pure-stdlib HTTP
server. One shared :class:`arise.assistant.Assistant` answers requests,
guarded by a lock. Run it with ``python -m arise.ui`` (or ``ui.bat``).
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .assistant import Assistant

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ARISE</title>
<style>
  :root{
    --bg:#0b0e1a; --panel:#141a2e; --panel2:#1b2240;
    --violet:#7c5cff; --violet-dim:#4d3a99;
    --text:#e8e9f5; --muted:#9aa0bd;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{height:100%}
  body{
    background:var(--bg); color:var(--text);
    font-family:"Segoe UI",system-ui,sans-serif;
    display:flex; flex-direction:column;
  }
  header{
    display:flex; align-items:center; gap:12px;
    padding:14px 20px; border-bottom:1px solid var(--panel2);
    background:linear-gradient(180deg,#10142a,#0b0e1a);
  }
  header h1{
    font-size:22px; letter-spacing:6px; color:var(--violet);
    text-shadow:0 0 12px rgba(124,92,255,.6);
  }
  header .tag{font-size:12px;color:var(--muted)}
  #chip{
    margin-left:auto; font-size:11px; color:var(--muted);
    border:1px solid var(--violet-dim); border-radius:999px;
    padding:4px 10px; background:rgba(124,92,255,.08);
    max-width:45%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
  }
  #chip.neural{color:#b9a6ff; border-color:var(--violet)}
  #chat{
    flex:1; overflow-y:auto; padding:20px;
    display:flex; flex-direction:column; gap:10px;
  }
  .bubble{
    max-width:72%; padding:10px 14px; border-radius:14px;
    font-size:14px; line-height:1.45;
    white-space:pre-wrap; overflow-wrap:break-word;
  }
  .user{
    align-self:flex-end; background:var(--violet); color:#0b0e1a;
    border-bottom-right-radius:4px; font-weight:500;
  }
  .bot{
    align-self:flex-start; background:var(--panel);
    border:1px solid var(--panel2); border-bottom-left-radius:4px;
  }
  form{
    display:flex; gap:10px; padding:14px 20px;
    border-top:1px solid var(--panel2); background:#10142a;
  }
  #msg{
    flex:1; padding:11px 14px; border-radius:10px;
    border:1px solid var(--violet-dim); background:var(--panel);
    color:var(--text); font-size:14px; outline:none;
  }
  #msg:focus{border-color:var(--violet); box-shadow:0 0 8px rgba(124,92,255,.35)}
  button{
    padding:11px 22px; border:none; border-radius:10px;
    background:var(--violet); color:#0b0e1a; font-weight:600;
    font-size:14px; cursor:pointer;
  }
  button:hover{filter:brightness(1.12)}
</style>
</head>
<body>
<header>
  <h1>ARISE</h1>
  <span class="tag">your own AI &mdash; fully local, built from scratch</span>
  <span id="chip">loading&hellip;</span>
</header>
<div id="chat"></div>
<form id="bar">
  <input id="msg" autocomplete="off" placeholder="Speak, and it shall arise&hellip;">
  <button type="submit">Send</button>
</form>
<script>
  var chat = document.getElementById('chat');
  var msg = document.getElementById('msg');

  function addBubble(text, cls) {
    var div = document.createElement('div');
    div.className = 'bubble ' + cls;
    div.textContent = text;  /* textContent escapes any HTML in messages */
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
    return div;
  }

  document.getElementById('bar').addEventListener('submit', function (e) {
    e.preventDefault();
    var text = msg.value.trim();
    if (!text) return;
    msg.value = '';
    addBubble(text, 'user');
    var pending = addBubble('\\u2026', 'bot');
    fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: text})
    }).then(function (r) { return r.json(); })
      .then(function (d) {
        pending.textContent = d.reply || '(no reply)';
        chat.scrollTop = chat.scrollHeight;
      })
      .catch(function (err) { pending.textContent = '[error] ' + err; });
    msg.focus();
  });

  fetch('/api/status')
    .then(function (r) { return r.json(); })
    .then(function (d) {
      var chip = document.getElementById('chip');
      chip.textContent = d.status;
      if (d.neural) chip.classList.add('neural');
    })
    .catch(function () {});

  addBubble('I have risen. Ask me anything.', 'bot');
  msg.focus();
</script>
</body>
</html>
"""


def _make_handler(
    assistant: Assistant, lock: threading.Lock
) -> "type[BaseHTTPRequestHandler]":
    """Build a request handler class bound to one shared assistant."""

    class AriseHandler(BaseHTTPRequestHandler):
        """Serves the chat page plus the /api/chat and /api/status endpoints."""

        def log_message(self, format: str, *args: object) -> None:
            """Silence per-request logging; the console keeps one startup line."""

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict, code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                with lock:
                    payload = {
                        "status": assistant.status(),
                        "neural": assistant.neural_available,
                    }
                self._send_json(payload)
            else:
                self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
                self._send_json({"error": "not found"}, code=404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8", errors="replace"))
                text = str(data.get("text", "")).strip()
            except (ValueError, AttributeError):
                self._send_json({"error": "bad request"}, code=400)
                return
            if not text:
                self._send_json({"reply": "(say something first)"})
                return
            try:
                with lock:
                    reply = assistant.respond(text)
            except Exception as exc:  # keep the server alive on skill errors
                reply = f"[error] {exc}"
            self._send_json({"reply": reply})

    return AriseHandler


def main(port: int = 8765) -> None:
    """Start the ARISE web UI on ``port`` (falling back to port+1..port+5)."""
    root = Path(__file__).resolve().parents[1]
    assistant = Assistant(root)
    lock = threading.Lock()
    handler = _make_handler(assistant, lock)

    server = None
    chosen = port
    for candidate in range(port, port + 6):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), handler)
            chosen = candidate
            break
        except OSError:
            continue
    if server is None:
        print(f"ARISE UI: ports {port}-{port + 5} are all in use; nothing started.")
        return

    url = f"http://127.0.0.1:{chosen}/"

    def _open_browser() -> None:
        time.sleep(0.4)
        webbrowser.open(url)

    threading.Thread(target=_open_browser, daemon=True).start()
    print(f"ARISE UI running at {url}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nARISE UI stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
