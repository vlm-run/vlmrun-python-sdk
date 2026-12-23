"""Tests for ``vlmrun rt`` against a stand-in gateway."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import pytest

pytest.importorskip("websockets")
cv2 = pytest.importorskip("cv2")
import numpy as np  # noqa: E402

from tests.realtime_gateway import FakeGateway  # noqa: E402
from vlmrun.cli._cli.realtime import DEMO_FORMAT, DEMO_MODEL  # noqa: E402


def write_video(path: Path, frames: int) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 30, (320, 240))
    for i in range(frames):
        writer.write(np.full((240, 320, 3), i % 255, np.uint8))
    writer.release()
    return path


async def run_cli(
    *args: str, interrupt_after: float | None = None
) -> tuple[int, str, str]:
    env = {**os.environ, "VLMRUN_API_KEY": "sk-test"}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vlmrun.cli.cli", "rt", *args, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    if interrupt_after:
        await asyncio.sleep(interrupt_after)
        proc.send_signal(signal.SIGINT)
    out, err = await asyncio.wait_for(proc.communicate(), 60)
    return proc.returncode, out.decode(), err.decode()


def stats_of(out: str) -> dict:
    return json.loads(out[out.rindex("{\n") :])


def test_a_video_file_at_5_fps_prints_replies_then_stats(tmp_path):
    video = str(write_video(tmp_path / "clip.avi", 30))

    async def scenario():
        async with FakeGateway() as gateway:
            args = (video, "--fps", "5", "--no-window", "--url", gateway.url())
            return gateway, *(await run_cli(*args))

    gateway, code, out, err = asyncio.run(scenario())
    assert code == 0, err
    first = json.loads(out.splitlines()[0])
    assert json.loads(first["content"]["text"])["caption"] == "frame 1"
    assert stats_of(out)["reads"] == 2 and "sending 5 fps" in err
    assert 4 <= gateway.frames <= 7
    create = gateway.creates[0]
    assert (create["model"], create["response_format"]) == (DEMO_MODEL, DEMO_FORMAT)


def test_ctrl_c_still_prints_stats_and_a_missing_display_falls_back(tmp_path):
    video = str(write_video(tmp_path / "long.avi", 300))

    async def scenario():
        async with FakeGateway() as gateway:
            return await run_cli(video, "--url", gateway.url(), interrupt_after=4.0)

    code, out, err = asyncio.run(scenario())
    assert code == 0, err
    assert stats_of(out)["reads"] == 2


def test_model_and_prompt_flags_replace_the_demo(tmp_path):
    video = str(write_video(tmp_path / "clip.avi", 5))
    flags = ["--model", "facebook/sam3.1", "--method", "segment", "--prompt", "car"]

    async def scenario():
        async with FakeGateway(redirect=False) as gateway:
            args = (video, *flags, "--no-window", "--url", gateway.url())
            return gateway, *(await run_cli(*args))

    gateway, code, _, err = asyncio.run(scenario())
    assert code == 0, err
    assert gateway.creates[0] == {
        "type": "session.create",
        "version": "v1alpha",
        "model": "facebook/sam3.1",
        "method": "segment",
        "prompt": "car",
    }


def test_a_failed_session_exits_non_zero(tmp_path):
    video = str(write_video(tmp_path / "clip.avi", 30))

    async def scenario():
        async with FakeGateway(redirect=False, abort_after=1) as gateway:
            args = (video, "--fps", "5", "--no-window", "--url", gateway.url())
            return await run_cli(*args)

    code, out, err = asyncio.run(scenario())
    assert code == 1, (out, err)
    assert "connection_closed" in stats_of(out)["error"]


def test_edge_and_region_flags_reach_the_socket(tmp_path):
    video = str(write_video(tmp_path / "clip.avi", 5))

    async def scenario():
        async with FakeGateway(redirect=False) as gateway:
            flags = ("--edge", "none", "--region", "us-east")
            args = (video, *flags, "--no-window", "--url", gateway.url())
            return gateway, *(await run_cli(*args))

    gateway, code, _, err = asyncio.run(scenario())
    assert code == 0, err
    assert gateway.paths == ["/v1/ws?edge=none&region=us-east"]
