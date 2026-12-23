"""``vlmrun rt``: stream a webcam, video file or stream URL and show each reply live."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import textwrap
import time
from typing import TYPE_CHECKING, Any, Optional, get_args

import typer
from rich.console import Console
from rich.markup import escape

from vlmrun.client import VLMRun
from vlmrun.client.exceptions import VLMRunError
from vlmrun.client.types import RealtimeEdge, RealtimeRegion
from vlmrun.common.dependencies import require_cv2

if TYPE_CHECKING:
    from vlmrun.client.realtime import Realtime, RealtimeSession, Reply

MAX_WIDTH = 640

RT_HELP = """Stream a webcam, video file or stream URL to the Realtime API.

A window shows each reply on the frame; without one (or with --no-window),
replies print as JSON lines. On exit it prints the session stats.

Needs the realtime extra: pip install "vlmrun\\[realtime]"

Examples:

  vlmrun rt --model roboflow/rfdetr-large                  # webcam 0
  vlmrun rt clip.mp4 --model roboflow/rfdetr-large --fps 5
  vlmrun rt rtsp://cam/stream --model facebook/sam3.1 --prompt person
  vlmrun rt --model google/gemma4-e2b-it --prompt "Describe the frame."
"""

console = Console(stderr=True)


def one_of(value: str | None, choices: Any) -> str | None:
    """Return ``value`` if it is one of a ``Literal``'s values, else a usage error."""
    if value is None or value in get_args(choices):
        return value
    raise typer.BadParameter(f"{value!r} is not one of {', '.join(get_args(choices))}")


def has_display() -> bool:
    """False on a Linux host with no X or Wayland display, where OpenCV's GUI aborts."""
    return sys.platform != "linux" or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def overlay(img: Any, reply: Reply | None, hud: str) -> Any:
    """Draw the reply and a status line on the bottom of the frame."""
    cv2 = require_cv2()
    h, w = img.shape[:2]
    data = reply.data if reply else None
    if isinstance(data, dict):
        lines = [
            f"{k}: {', '.join(map(str, v)) if isinstance(v, list) else v}"
            for k, v in data.items()
        ]
    else:
        lines = [reply.text if reply else "..."]
    lines = [p for line in lines for p in textwrap.wrap(line, max(20, w // 12)) or [""]]
    lines.append(hud)
    top = h - 26 * len(lines) - 12
    shade = img.copy()
    cv2.rectangle(shade, (0, top), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(shade, 0.6, img, 0.4, 0)
    for i, line in enumerate(lines):
        color = (180, 180, 180) if i == len(lines) - 1 else (255, 255, 255)
        xy = (10, top + 24 + 26 * i)
        cv2.putText(img, line, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return img


async def stream(
    session: RealtimeSession, cap: Any, frame_s: float, window: bool
) -> None:
    """Send the source's frames until it ends, the session ends or the user quits."""
    cv2 = require_cv2()
    printed = None
    while not session.closed:
        started = time.monotonic()
        ok, frame = await asyncio.to_thread(cap.read)
        if not ok:
            break
        if frame.shape[1] > MAX_WIDTH:
            frame = cv2.resize(
                frame, (MAX_WIDTH, frame.shape[0] * MAX_WIDTH // frame.shape[1])
            )
        await session.offer(frame)
        reply = session.latest
        if window:
            lat = f"{reply.latency_ms:.0f} ms" if reply and reply.latency_ms else "-"
            hud = f"dropped {session.dropped}  latency {lat}  (q to quit)"
            try:
                cv2.imshow("vlmrun rt", overlay(frame, reply, hud))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            except cv2.error:
                window = False
        elif reply is not printed:
            print(json.dumps({"frame_id": reply.frame_id, "content": reply.content}))
            printed = reply
        await asyncio.sleep(max(0.0, frame_s - (time.monotonic() - started)))
    if window:
        cv2.destroyAllWindows()


async def run(realtime: Realtime, source: str, window: bool, **create: Any) -> None:
    """Open the source and a session, stream, then print ``session.stats``."""
    cv2 = require_cv2()
    with contextlib.suppress(NotImplementedError):
        task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, task.cancel)
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise typer.BadParameter(f"Could not open {source!r}", param_hint="SOURCE")
    frame_s = 0.0 if isinstance(src, int) else 1 / (cap.get(cv2.CAP_PROP_FPS) or 30)
    async with realtime.connect(**create) as session:
        console.print(
            f"session {session.id} max_fps={session.max_fps:g} -> sending {session.fps:g} fps"
        )
        try:
            await stream(session, cap, frame_s, window)
        except asyncio.CancelledError:
            pass
        finally:
            cap.release()
    error = str(session.error or "session closed before session.stats")
    print(json.dumps(session.stats or {"error": error}, indent=2))
    if session.stats is None:
        raise typer.Exit(1)


def rt(
    ctx: typer.Context,
    source: str = typer.Argument("0", help="Webcam index, video file or stream URL."),
    model: str = typer.Option(
        ..., "--model", "-m", help="Model id, e.g. roboflow/rfdetr-large."
    ),
    method: Optional[str] = typer.Option(
        None, "--method", help="Model method. Default: the model's default."
    ),
    prompt: Optional[str] = typer.Option(
        None, "--prompt", "-p", help="Text sent with every frame."
    ),
    fps: Optional[float] = typer.Option(
        None, "--fps", help="Frames per second to send. Default: the session's max_fps."
    ),
    url: Optional[str] = typer.Option(
        None, "--url", help="Realtime API socket. Default: /ws on the gateway."
    ),
    edge: Optional[str] = typer.Option(
        None,
        "--edge",
        callback=lambda v: one_of(v, RealtimeEdge),
        help="Edge cluster to serve the session (us-west, us-east), or 'none' for the gateway.",
    ),
    region: Optional[str] = typer.Option(
        None,
        "--region",
        callback=lambda v: one_of(v, RealtimeRegion),
        help="Region to serve the session (us-west, us-central, us-east).",
    ),
    no_window: bool = typer.Option(
        False, "--no-window", help="Print replies as JSON lines instead of a window."
    ),
) -> None:
    """Stream a video source to the Realtime API."""
    from vlmrun.client.realtime import Realtime

    client: VLMRun = ctx.obj
    realtime = Realtime(client, url) if url else client.gateway.realtime
    window = not no_window and has_display()
    try:
        asyncio.run(
            run(
                realtime,
                source,
                window,
                model=model,
                method=method,
                prompt=prompt,
                fps=fps,
                edge=edge,
                region=region,
            )
        )
    except KeyboardInterrupt:
        pass
    except VLMRunError as e:
        console.print(f"[red]Error:[/] {escape(str(e))}")
        raise typer.Exit(1)
