"""VLM Run Realtime API: stream frames over ``WS /v1/ws`` on the gateway."""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, get_args, get_origin
from urllib.parse import urlencode

from loguru import logger
from PIL import Image
from pydantic import BaseModel, ConfigDict

from vlmrun.client.exceptions import ConfigurationError, RealtimeError
from vlmrun.client.types import RealtimeEdge, RealtimeRegion
from vlmrun.common.dependencies import require_cv2, require_websockets
from vlmrun.constants import gateway_base_url
from vlmrun.types.abstract import VLMRunProtocol

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

REALTIME_PATH = "/ws"
_DONE = object()
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def realtime_url(gateway_url: str | None = None) -> str:
    """Return the Realtime API socket for a gateway URL.

    Args:
        gateway_url: Gateway base URL. Falls back to the SDK's gateway default.

    Returns:
        str: e.g. ``wss://gateway.vlm.run/v1/ws``.
    """
    scheme, _, rest = gateway_base_url(gateway_url).rstrip("/").partition("://")
    return f"{'ws' if scheme == 'http' else 'wss'}://{rest}{REALTIME_PATH}"


def schema(name: str = "frame", **fields: type) -> dict:
    """Build a JSON-schema ``response_format`` from field types.

    Args:
        name: Schema name.
        **fields: Field name to ``str``, ``int``, ``float``, ``bool`` or ``list[T]``.

    Returns:
        dict: A ``json_schema`` response format, e.g. for ``schema(tags=list[str])``.
    """

    def to_json(t: type) -> dict:
        if get_origin(t) is list:
            return {"type": "array", "items": to_json((get_args(t) or (str,))[0])}
        return {"type": _JSON_TYPES[t]}

    properties = {k: to_json(t) for k, t in fields.items()}
    body = {"type": "object", "properties": properties, "required": list(fields)}
    return {"type": "json_schema", "json_schema": {"name": name, "schema": body}}


def encode(frame: np.ndarray | Image.Image | bytes | str | Path) -> bytes:
    """Return the JPEG bytes for a frame.

    Args:
        frame: A BGR numpy array (as from OpenCV), a PIL image, encoded image
            bytes, or an image file path.

    Returns:
        bytes: The encoded frame.

    Raises:
        DependencyError: If a numpy frame is given and OpenCV is not installed.
        ValueError: If OpenCV cannot encode the frame.
    """
    if isinstance(frame, Image.Image):
        buffer = io.BytesIO()
        frame.convert("RGB").save(buffer, format="JPEG", quality=80)
        return buffer.getvalue()
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    if isinstance(frame, (str, Path)):
        return Path(frame).read_bytes()
    if cv2 is None:
        require_cv2()
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Could not encode the frame as JPEG")
    return jpg.tobytes()


class Reply(BaseModel):
    """The model's reply for one frame (a ``realtime.delta.v1alpha`` event)."""

    model_config = ConfigDict(frozen=True)

    frame_id: int | None = None
    content: dict
    latency_ms: float | None = None

    @property
    def text(self) -> str:
        """The reply text, or an empty string for a reply without text."""
        return self.content.get("text") or ""

    @property
    def data(self) -> Any:
        """``content.data``, else the text parsed as JSON, else None."""
        if "data" in self.content:
            return self.content["data"]
        try:
            return json.loads(self.text)
        except ValueError:
            return None


class RealtimeSession:
    """An open Realtime API session. Get one from :meth:`Realtime.connect`."""

    def __init__(
        self, ws: Any, created: dict, fps: float | None, websockets: Any
    ) -> None:
        """Start reading the session's events.

        Args:
            ws: The open websocket.
            created: The ``session.created`` event.
            fps: Frames per second to send; capped at the session's ``max_fps``.
            websockets: The ``websockets`` module.
        """
        self.info = created
        self.id: str = created["session_id"]
        self.max_fps: float = created["max_fps"]
        self.fps: float = min(fps or self.max_fps, self.max_fps)
        self.latest: Reply | None = None
        self.dropped = 0
        self.errors: list[RealtimeError] = []
        self.error: RealtimeError | None = None
        self.stats: dict | None = None
        self._ws = ws
        self._websockets = websockets
        self._next = 0.0
        self._closing = False
        self._replies: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._done = asyncio.Event()
        self._reader = asyncio.create_task(self._read())

    @property
    def closed(self) -> bool:
        """True once the session has ended."""
        return self._done.is_set()

    async def send(self, frame: np.ndarray | Image.Image | bytes) -> None:
        """Send a frame, waiting for the next slot at ``fps``.

        Args:
            frame: A BGR numpy array, a PIL image, or encoded image bytes.
        """
        await asyncio.sleep(max(0.0, self._next - time.monotonic()))
        await self._push(frame)

    async def offer(self, frame: np.ndarray | Image.Image | bytes) -> bool:
        """Send a frame only if a slot at ``fps`` is free now.

        Call it on every frame of a live source; frames between slots are skipped.

        Args:
            frame: A BGR numpy array, a PIL image, or encoded image bytes.

        Returns:
            bool: True if the frame was sent.
        """
        if self.closed or time.monotonic() < self._next:
            return False
        await self._push(frame)
        return True

    async def close(self, timeout: float = 5.0) -> dict | None:
        """End the session.

        Args:
            timeout: Seconds to wait for ``session.stats``.

        Returns:
            dict | None: The ``session.stats`` event, if it arrived.
        """
        self._closing = True
        if not self.closed:
            try:
                await self._ws.send(json.dumps({"type": "session.close"}))
                await asyncio.wait_for(self._done.wait(), timeout)
            except (asyncio.TimeoutError, self._websockets.ConnectionClosed):
                pass
        await self._ws.close()
        await asyncio.gather(self._reader, return_exceptions=True)
        return self.stats

    async def __aiter__(self) -> AsyncIterator[Reply]:
        """Yield replies until the session ends.

        Raises:
            RealtimeError: If the session ended on an error without stats.
        """
        while (reply := await self._replies.get()) is not _DONE:
            yield reply
        self._put(_DONE)
        if self.error and self.stats is None:
            raise self.error

    def _put(self, item: Any) -> None:
        if self._replies.full():
            self._replies.get_nowait()
        self._replies.put_nowait(item)

    async def _push(self, frame: Any) -> None:
        self._next = time.monotonic() + 1 / self.fps
        await self._ws.send(encode(frame))

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                event = json.loads(raw)
                match event["type"]:
                    case "realtime.delta.v1alpha":
                        self.latest = Reply.model_validate(event)
                        self._put(self.latest)
                    case "frame.dropped":
                        self.dropped += 1
                    case "error" if event.get("frame") is not None:
                        self.errors.append(RealtimeError.from_event(event))
                    case "error":
                        self.error = RealtimeError.from_event(event)
                        logger.warning(str(self.error))
                    case "session.stats":
                        self.stats = event
                        break
        except self._websockets.ConnectionClosed as e:
            if not self._closing and self.error is None:
                self.error = RealtimeError(
                    message=f"Connection closed before session.stats: {e}",
                    error_type="connection_closed",
                )
        finally:
            self._done.set()
            self._put(_DONE)


class Realtime:
    """Realtime API resource: one session streams frames and gets a reply per frame."""

    def __init__(self, client: VLMRunProtocol, url: str | None = None) -> None:
        """Initialize the Realtime resource.

        Args:
            client: VLM Run client (provides the API key).
            url: Realtime API socket. Defaults to ``/ws`` on the gateway.
        """
        self._client = client
        self.url = url or realtime_url()

    @asynccontextmanager
    async def connect(
        self,
        model: str,
        method: str | None = None,
        *,
        prompt: str | None = None,
        response_format: dict | None = None,
        fps: float | None = None,
        edge: RealtimeEdge | None = None,
        region: RealtimeRegion | None = None,
        **options: Any,
    ) -> AsyncIterator[RealtimeSession]:
        """Open a session, and close it on exit.

        Waits in the session queue, follows an edge redirect, and falls back to
        the gateway once. Unset values take the API's defaults.

        Args:
            model: Model id, e.g. ``roboflow/rfdetr-large``.
            method: Model method. Defaults to the model's default method.
            prompt: Text sent with every frame.
            response_format: A JSON-schema response format, e.g. from :func:`schema`.
            fps: Frames per second to send. Defaults to the session's ``max_fps``.
            edge: An edge cluster to serve the session, or ``"none"`` to stay on
                the gateway. Defaults to the nearest edge with room.
            region: A region to serve the session in (``us-west``,
                ``us-central``, ``us-east``). Defaults to the nearest.
            **options: Other ``session.create`` fields (``max_tokens``,
                ``method_params``, ...).

        Yields:
            RealtimeSession: The open session.

        Raises:
            ConfigurationError: If the client has no API key.
            DependencyError: If ``websockets`` is not installed.
            RealtimeError: If the gateway refuses the session.
        """
        if not self._client.api_key:
            raise ConfigurationError(
                message="The Realtime API needs an API key",
                suggestion="Set VLMRUN_API_KEY, or pass api_key= to VLMRun",
            )
        websockets = require_websockets(extra="realtime")
        create = {
            "type": "session.create",
            "version": "v1alpha",
            "model": model,
            "method": method,
            "prompt": prompt,
            "response_format": response_format,
            **options,
        }
        create = {k: v for k, v in create.items() if v is not None}
        query = urlencode(
            {k: v for k, v in {"edge": edge, "region": region}.items() if v}
        )
        url = (
            f"{self.url}{'&' if '?' in self.url else '?'}{query}" if query else self.url
        )
        ws, created = await self._open(websockets, create, url)
        session = RealtimeSession(ws, created, fps, websockets)
        try:
            yield session
        finally:
            await session.close()

    async def _open(
        self, websockets: Any, create: dict, gateway: str
    ) -> tuple[Any, dict]:
        url, key, fallback = gateway, self._client.api_key, None
        failures = (OSError, websockets.InvalidStatus, websockets.ConnectionClosed)
        while True:
            try:
                ws, event = await self._handshake(websockets, url, key, create)
            except failures:
                if fallback is None:
                    raise
                url, key, fallback = fallback, self._client.api_key, None
                continue
            if event["type"] == "session.created":
                return ws, event
            await ws.close()
            trusted = event.get("fallback") if url == gateway else None
            if event["type"] == "session.redirect":
                logger.info(
                    f"Redirected to {event.get('edge')} ({event.get('region')})"
                )
                url, key = event["url"], event["client_secret"]
                fallback = trusted or fallback
            elif fallback or trusted:
                url, key, fallback = fallback or trusted, self._client.api_key, None
            else:
                raise RealtimeError.from_event(event)

    @staticmethod
    async def _handshake(
        websockets: Any, url: str, key: str, create: dict
    ) -> tuple[Any, dict]:
        ws = await websockets.connect(
            url, additional_headers={"Authorization": f"Bearer {key}"}, max_size=None
        )
        try:
            await ws.send(json.dumps(create))
            while (event := json.loads(await ws.recv()))["type"] == "session.queued":
                logger.info(f"Queued at position {event.get('position')}")
        except BaseException:
            await ws.close()
            raise
        return ws, event
