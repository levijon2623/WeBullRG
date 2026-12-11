"""
uw_ws_compat.py -- a drop-in for websocket-client's WebSocketApp, built on the `websockets` package so the connection
offers permessage-deflate COMPRESSION (user, 2026-12-10).

WHY. Unusual Whales (email 2026-12-10): from Sunday 2026-12-20 every WebSocket connection must use permessage-deflate,
or it receives no data. websocket-client (what uw_ws_greeks.py / uw_ws_shadow.py / unusual_whales_client.py used) cannot
negotiate it; `websockets` does by default. Test hook from UW: append &checkCompression=true to the URL -> a client that
does not offer compression is refused with HTTP 400.

USE. `import uw_ws_compat as websocket` in place of `import websocket`; the WebSocketApp calls the code already makes
keep working: WebSocketApp(url, on_open, on_message, on_error, on_close), .run_forever(ping_interval, ping_timeout)
(blocking, may be called again on the same object), .send(text), .close(). Callbacks get (app, ...) like websocket-client;
messages arrive as str (text frames). A refused handshake is passed to on_error with .status_code set, as
unusual_whales_client's on_error expects.

BOX. The bot venv is never installed into: `websockets` lives in /root/bot_engine/pylib-ws (pip install --target),
put on sys.path here when that folder exists.
"""
from __future__ import annotations

import os
import sys
import threading

_EXTRA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pylib-ws"))
if os.path.isdir(_EXTRA) and _EXTRA not in sys.path:
    sys.path.insert(0, _EXTRA)

from websockets.exceptions import ConnectionClosed, InvalidStatus      # noqa: E402
from websockets.sync.client import connect                             # noqa: E402


class WebSocketApp:
    def __init__(self, url, on_open=None, on_message=None, on_error=None, on_close=None, **_ignored):
        self.url = url
        self.on_open, self.on_message, self.on_error, self.on_close = on_open, on_message, on_error, on_close
        self._ws = None
        self._closing = False
        self._lock = threading.Lock()

    def run_forever(self, ping_interval=20, ping_timeout=10, **_ignored):
        if self._closing:
            return
        code = None
        try:
            with connect(self.url, compression="deflate", open_timeout=20, max_size=None,
                         ping_interval=ping_interval or None, ping_timeout=ping_timeout or None) as ws:
                with self._lock:
                    self._ws = ws
                if self.on_open:
                    self.on_open(self)
                for msg in ws:
                    if self._closing:
                        break
                    if self.on_message:
                        if isinstance(msg, (bytes, bytearray)):
                            msg = msg.decode("utf-8", "replace")
                        self.on_message(self, msg)
        except InvalidStatus as e:                       # handshake refused (400 = no compression offered, 401/403 plan)
            code = e.response.status_code
            err = ConnectionError(f"WebSocket handshake refused: HTTP {code}")
            err.status_code = code
            if self.on_error:
                self.on_error(self, err)
        except ConnectionClosed:
            pass
        except Exception as e:                           # noqa: BLE001 -- same contract as websocket-client: report, return
            if not self._closing and self.on_error:
                self.on_error(self, e)
        finally:
            with self._lock:
                self._ws = None
            if self.on_close:
                try:
                    self.on_close(self, code, None)
                except Exception:                        # noqa: BLE001
                    pass

    def send(self, data):
        with self._lock:
            ws = self._ws
        if ws is None:
            raise ConnectionError("WebSocket is not connected")
        ws.send(data)

    def close(self, **_ignored):
        self._closing = True
        with self._lock:
            ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:                            # noqa: BLE001
                pass
