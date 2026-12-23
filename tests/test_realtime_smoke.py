"""Smoke tests: every realtime model the gateway catalog lists, on the real gateway."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import urllib.request

import pytest

pytest.importorskip("websockets")
cv2 = pytest.importorskip("cv2")
import numpy as np  # noqa: E402

from vlmrun.client import VLMRun  # noqa: E402
from vlmrun.client.realtime import Reply, schema  # noqa: E402
from vlmrun.constants import gateway_base_url  # noqa: E402

pytestmark = pytest.mark.smoke

API_KEY = os.environ.get("VLMRUN_API_KEY", "").strip() or "vlmrun"
CATALOG = f"{gateway_base_url().removesuffix('/v1')}/openai/models"
TIMEOUT_S = 90
CAPTION = {
    "prompt": "Return JSON with a short 'caption' and 'tags' for this image.",
    "response_format": schema(caption=str, tags=list[str]),
}


def sessions() -> list:
    request = urllib.request.Request(
        CATALOG, headers={"Authorization": f"Bearer {API_KEY}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            models = [m for m in json.load(response)["data"] if m.get("realtime")]
    except OSError as e:
        return [
            pytest.param(
                None, None, {}, marks=pytest.mark.skip(f"catalog: {e}"), id="catalog"
            )
        ]
    params = []
    for m in models:
        caps = m.get("capabilities") or {}
        if (
            m.get("task") == "chat"
            and not m.get("default_method")
            and caps.get("supports_json_schema")
        ):
            kwargs = CAPTION
        elif m.get("task") != "embed" and "text" in caps.get(
            "supported_input_types", []
        ):
            kwargs = {"prompt": "circle"}
        else:
            kwargs = {}
        for method in [
            m.get("default_method") or None,
            *m["realtime"].get("streams", []),
        ]:
            params.append(
                pytest.param(
                    m["id"], method, kwargs, id=f"{m['id']}:{method or 'default'}"
                )
            )
    return params


def scene() -> np.ndarray:
    frame = np.full((240, 320, 3), 255, np.uint8)
    cv2.circle(frame, (90, 120), 50, (0, 0, 255), -1)
    cv2.putText(
        frame, "VLM RUN", (160, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3
    )
    return frame


@pytest.mark.parametrize(("model", "method", "kwargs"), sessions())
def test_a_session_returns_a_reply_and_stats(model, method, kwargs):
    realtime = VLMRun(api_key=API_KEY, require_api_key=False).gateway.realtime

    async def run() -> tuple[Reply, dict | None]:
        async with realtime.connect(model, method, **kwargs) as session:
            await session.send(scene())
            reply = await anext(aiter(session))
        return reply, session.stats

    reply, stats = asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))
    assert reply.frame_id == 0 and reply.content.get("object")
    assert stats and stats["reads"] >= 1 and stats["cost"] > 0
    if kwargs is CAPTION:
        assert isinstance(reply.data["caption"], str) and reply.data["caption"]


@pytest.mark.parametrize(
    "args",
    [
        ("--model", "google/gemma4-e2b-it", "--prompt", "Describe the frame."),
        ("--model", "roboflow/rfdetr-large"),
    ],
    ids=["chat", "detect"],
)
def test_the_cli_streams_a_video_file(tmp_path, args):
    video = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(20):
        writer.write(scene())
    writer.release()
    command = [sys.executable, "-m", "vlmrun.cli.cli", "rt", video, "--fps", "2"]
    proc = subprocess.run(
        [*command, "--no-window", *args],
        env={**os.environ, "VLMRUN_API_KEY": API_KEY},
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout
    assert json.loads(text[text.rindex("{\n") :]).get("reads", 0) >= 1, text
