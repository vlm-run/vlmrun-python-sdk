"""A Realtime API stand-in shared by the realtime client and CLI tests."""

from __future__ import annotations

import json
import os

import websockets

os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

STATS = {
    "reads": 2,
    "dropped": 1,
    "errors": 1,
    "cost": 0.01,
    "p50_ms": 12.5,
    "fps": 4.0,
}


class FakeGateway:
    """A Realtime API stand-in: `gateway` queues and redirects to `edge`, which runs the session.

    Frame 2 is dropped, frame 3 errors, every other frame gets a caption + tags reply.
    """

    def __init__(
        self,
        redirect=True,
        edge_fails=False,
        open_error=None,
        max_fps=20.0,
        edge_redirect=None,
        abort_after=None,
        queue_forever=False,
    ):
        self.redirect, self.edge_fails, self.open_error = (
            redirect,
            edge_fails,
            open_error,
        )
        self.max_fps, self.edge_redirect = max_fps, edge_redirect
        self.abort_after, self.queue_forever = abort_after, queue_forever
        self.disconnects = 0
        self.paths: list[str] = []
        self.auth: list[tuple[str, str]] = []
        self.creates: list[dict] = []
        self.frames = 0

    async def __aenter__(self) -> "FakeGateway":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    async def start(self):
        self.gateway = await websockets.serve(
            lambda ws: self.handle(ws, "gateway"), "127.0.0.1", 0
        )
        self.edge = await websockets.serve(
            lambda ws: self.handle(ws, "edge"), "127.0.0.1", 0
        )

    async def stop(self):
        for server in (self.gateway, self.edge):
            server.close()
            await server.wait_closed()

    def url(self, which="gateway", query=""):
        port = getattr(self, which).sockets[0].getsockname()[1]
        return f"ws://127.0.0.1:{port}/v1/ws{query}"

    async def handle(self, ws, where):
        if "edge=none" in ws.request.path:
            where = "fallback"
        self.auth.append((where, ws.request.headers["Authorization"]))
        self.paths.append(ws.request.path)
        create = json.loads(await ws.recv())
        self.creates.append(create)
        if self.open_error:
            error = {"error_type": self.open_error, "message": "nope", "frame": None}
            await ws.send(json.dumps({"type": "error", **error}))
            return await ws.close(1008)
        if self.queue_forever:
            await ws.send(json.dumps({"type": "session.queued", "position": 1}))
            await ws.wait_closed()
            self.disconnects += 1
            return
        if where == "gateway" and self.redirect:
            await ws.send(
                json.dumps(
                    {"type": "session.queued", "position": 1, "scope": "cluster"}
                )
            )
            redirect = {
                "type": "session.redirect",
                "url": self.url("edge"),
                "client_secret": "ek_edge",
                "edge": "e1",
                "region": "us-west",
                "fallback": self.url("gateway", "?edge=none"),
            }
            await ws.send(json.dumps(redirect))
            return await ws.close()
        if where == "edge" and self.edge_fails:
            return await ws.close(1013)
        if where == "edge" and self.edge_redirect:
            await ws.send(
                json.dumps({"type": "session.redirect", **self.edge_redirect})
            )
            return await ws.close()
        created = {
            "type": "session.created",
            "session_id": "s1",
            "max_fps": self.max_fps,
        }
        await ws.send(json.dumps(created))
        async for message in ws:
            if isinstance(message, bytes):
                if self.abort_after is not None and self.frames >= self.abort_after:
                    return await ws.close(1011)
                await ws.send(json.dumps(self.reply_to(message)))
            elif json.loads(message)["type"] == "session.close":
                await ws.send(
                    json.dumps({"type": "session.stats", "session_id": "s1", **STATS})
                )
                return await ws.close()

    def reply_to(self, frame: bytes) -> dict:
        self.frames += 1
        n = self.frames
        if n == 2:
            return {
                "type": "frame.dropped",
                "frame": n,
                "inflight": 1,
                "reason": "busy",
            }
        if n == 3:
            return {
                "type": "error",
                "error_type": "api_error",
                "message": "x",
                "frame": n,
            }
        text = json.dumps({"caption": f"frame {n}", "tags": ["cup", "desk"]})
        return {
            "type": "realtime.delta.v1alpha",
            "frame_id": n - 1,
            "latency_ms": 12.5,
            "content": {"object": "img.transcribe.json", "text": text},
        }
