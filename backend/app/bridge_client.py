"""Async BizHawk bridge server/client (Task 1.2).

Implements the Python side of the IPC protocol defined in
``docs/02-bizhawk-bridge.md``:

* Python listens as a TCP **server** on ``127.0.0.1:8766`` and accepts
  connections from ``bizhawk_bridge.lua`` (BizHawk's built-in
  ``comm.socketServer*`` dials outward to us).
* Every message is framed as ``{byte_length} {utf8_json}`` where
  ``{byte_length}`` is the exact UTF-8 byte length of the JSON payload,
  followed by a single ASCII space (``0x20``).
* **Turn-taking:** BizHawk sends exactly one outbound message per frame
  (``{"event": "poll"}`` when idle, a queued async event such as
  ``rom_loaded``, or a response ``{"id": N, ...}``) and reads exactly one
  inbound message. We must reply to *every* inbound message with the next
  queued request (``{"id": N, "cmd": "..."}``) or ``{"cmd": "noop"}``.
* **Reconnects:** if BizHawk restarts or the Lua script is reloaded, the
  accept loop keeps listening and a new connection replaces the old one.
  Requests that were in flight on the dead connection are re-queued and
  re-sent on the next connection.
* **Correlation:** every request carries a unique integer ``id``; the
  matching response (same ``id``) resolves the caller's future.

Usage::

    bridge = BizHawkBridge()
    await bridge.start()
    bridge.add_event_handler(on_rom_loaded)
    resp = await bridge.request("get_rom_info", timeout=10.0)
    if resp["ok"]:
        print(resp["data"])
    await bridge.stop()
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766  # must match PORT in bridge/bizhawk_bridge.lua

logger = logging.getLogger("retrotranslate.bridge")

#: Event handlers receive the full event dict (e.g. ``{"event": "rom_loaded", ...}``).
EventHandler = Callable[[dict[str, Any]], "None | Awaitable[None]"]


class BridgeError(Exception):
    """Raised when a bridge operation cannot be completed."""


class BridgeTimeout(BridgeError):
    """Raised when a request gets no response within its timeout."""


# ---------------------------------------------------------------------------
# Framing: "{byte_length} {utf8_json}"
# ---------------------------------------------------------------------------

def encode_frame(obj: dict[str, Any]) -> bytes:
    """Encode *obj* as a ``{byte_length} {utf8_json}`` frame."""
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return f"{len(payload)} ".encode("ascii") + payload


async def read_frame(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read one framed message from *reader*.

    Returns ``None`` when the peer closed the connection cleanly. Raises
    :class:`BridgeError` on a malformed header or a truncated payload.
    """
    try:
        header = await reader.readuntil(b" ")
    except asyncio.IncompleteReadError as exc:
        if exc.partial:
            raise BridgeError("bridge closed mid-header") from exc
        return None
    except (ConnectionError, OSError) as exc:
        raise BridgeError("bridge connection lost") from exc

    try:
        length = int(header[:-1].decode("ascii"))
    except ValueError as exc:
        raise BridgeError(f"malformed frame header: {header!r}") from exc
    if length < 0:
        raise BridgeError(f"negative frame length: {length}")

    try:
        payload = await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise BridgeError("bridge closed mid-frame") from exc
    except (ConnectionError, OSError) as exc:
        raise BridgeError("bridge connection lost") from exc

    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeError(f"invalid JSON payload: {exc}") from exc


# ---------------------------------------------------------------------------
# Bridge server
# ---------------------------------------------------------------------------

class BizHawkBridge:
    """Asyncio TCP server that speaks the BizHawk bridge protocol.

    One connection is active at a time; a newer connection replaces the
    previous one (BizHawk restarts / Lua script reloads). Requests are
    queued and handed to BizHawk one-per-frame via the poll/noop
    turn-taking contract; responses are correlated by ``id``.
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self._host = host
        self._port = port
        self._server: asyncio.Server | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._conn_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._inflight: dict[int, dict[str, Any]] = {}
        self._queue: deque[dict[str, Any]] = deque()
        self._ids = itertools.count(1)
        self._handlers: list[EventHandler] = []
        self._connected = asyncio.Event()
        self._stopped = False

    # -- lifecycle ----------------------------------------------------------

    @property
    def connected(self) -> bool:
        """True while a BizHawk connection is active."""
        return self._connected.is_set()

    async def start(self) -> None:
        """Bind the listening socket and accept BizHawk connections."""
        if self._server is not None:
            raise BridgeError("bridge already started")
        self._stopped = False
        self._server = await asyncio.start_server(
            self._on_client, self._host, self._port
        )
        logger.info("bridge listening on %s:%d", self._host, self._port)

    async def stop(self) -> None:
        """Stop accepting, drop the connection, and fail pending requests."""
        self._stopped = True
        # Drop the connection FIRST: Server.wait_closed() only returns once
        # the server is closed *and* every connection has been dropped, so
        # closing the server while BizHawk is still connected would hang.
        await self._drop_connection(fail_pending=True)
        if self._server is not None:
            self._server.close()
            self._server.close_clients()
            await self._server.wait_closed()
            self._server = None
        if self._conn_task is not None:
            self._conn_task.cancel()
            try:
                await self._conn_task
            except (asyncio.CancelledError, BridgeError):
                pass
            self._conn_task = None

    async def wait_connected(self, timeout: float | None = None) -> None:
        """Block until BizHawk connects (or *timeout* elapses)."""
        try:
            await asyncio.wait_for(self._connected.wait(), timeout)
        except TimeoutError as exc:
            raise BridgeTimeout(
                f"no BizHawk connection within {timeout}s"
            ) from exc

    # -- events -------------------------------------------------------------

    def add_event_handler(self, handler: EventHandler) -> None:
        """Register a sync or async callable for bridge events."""
        self._handlers.append(handler)

    def remove_event_handler(self, handler: EventHandler) -> None:
        self._handlers.remove(handler)

    # -- requests -----------------------------------------------------------

    async def request(
        self, cmd: str, timeout: float = 5.0, **kwargs: Any
    ) -> dict[str, Any]:
        """Send a request and wait for the correlated response.

        Returns the full response dict (``{"id", "ok", "data"|"error"}``).
        Raises :class:`BridgeTimeout` if no response arrives in time. The
        request survives connection drops: it is re-queued and re-sent when
        BizHawk reconnects, until the timeout fires.
        """
        if self._stopped:
            raise BridgeError("bridge is stopped")
        rid = next(self._ids)
        req: dict[str, Any] = {"id": rid, "cmd": cmd, **kwargs}
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        self._inflight[rid] = req
        self._queue.append(req)
        logger.debug("queued request id=%d cmd=%s", rid, cmd)
        try:
            return await asyncio.wait_for(fut, timeout)
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            self._inflight.pop(rid, None)
            raise BridgeTimeout(
                f"no response to {cmd!r} (id={rid}) within {timeout}s"
            ) from exc

    # -- connection handling --------------------------------------------------

    async def _on_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Accept callback: a new BizHawk connection replaces the old one."""
        peer = writer.get_extra_info("peername")
        logger.info("BizHawk connected from %s", peer)
        if self._writer is not None:
            logger.info("replacing previous BizHawk connection")
            old = self._writer
            await self._drop_connection(fail_pending=False)
            try:
                old.close()
                await old.wait_closed()
            except (ConnectionError, OSError):
                pass
        self._reader = reader
        self._writer = writer
        self._connected.set()
        self._conn_task = asyncio.create_task(self._serve_connection(reader, writer))

    async def _serve_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Poll/noop turn-taking loop for one connection."""
        try:
            while True:
                msg = await read_frame(reader)
                if msg is None:
                    break
                await self._handle_message(msg)
                await self._reply(writer)
        except BridgeError as exc:
            logger.warning("connection error: %s", exc)
        except (ConnectionError, OSError) as exc:
            logger.warning("connection lost: %s", exc)
        finally:
            await self._drop_connection(fail_pending=False, writer=writer)

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        logger.debug("recv: %r", msg)
        if "event" in msg and "id" not in msg:
            event = msg.get("event")
            if event == "poll":
                return
            logger.debug("event: %s", event)
            for handler in list(self._handlers):
                try:
                    result = handler(msg)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    logger.exception("event handler failed for %r", event)
            return

        if "id" in msg:
            fut = self._pending.pop(msg["id"], None)
            if fut is None:
                logger.debug("unsolicited response id=%s", msg["id"])
                return
            self._inflight.pop(msg["id"], None)
            if not fut.done():
                fut.set_result(msg)
            return

        logger.warning("message with neither 'event' nor 'id': %r", msg)

    async def _reply(self, writer: asyncio.StreamWriter) -> None:
        """Answer one inbound message: next queued request, or noop."""
        out = self._queue.popleft() if self._queue else {"cmd": "noop"}
        data = encode_frame(out)
        writer.write(data)
        await writer.drain()
        if out.get("cmd") != "noop":
            logger.debug("sent request id=%s cmd=%s", out.get("id"), out.get("cmd"))

    async def _drop_connection(
        self,
        *,
        fail_pending: bool,
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        """Tear down the current connection and re-queue in-flight requests.

        Only clears connection state if *writer* is still the current one —
        a stale connection task finishing after a reconnect must not clobber
        the new connection.
        """
        if writer is None or self._writer is writer:
            self._connected.clear()
            self._reader = None
            self._writer = None

        if fail_pending:
            for rid, fut in list(self._pending.items()):
                if not fut.done():
                    fut.set_exception(BridgeError("bridge stopped"))
            self._pending.clear()
            self._inflight.clear()
            self._queue.clear()
        else:
            # Re-queue requests that never got a response so they are re-sent
            # when BizHawk reconnects.
            for rid, fut in list(self._pending.items()):
                req = self._inflight.pop(rid, None)
                if req is not None and not fut.done():
                    self._queue.append(req)

        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass