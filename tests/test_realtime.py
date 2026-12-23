"""Tests for the Realtime API client against a stand-in gateway."""

from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("websockets")
cv2 = pytest.importorskip("cv2")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from tests.realtime_gateway import FakeGateway  # noqa: E402
from vlmrun.client import VLMRun  # noqa: E402
from vlmrun.client.exceptions import ConfigurationError, RealtimeError  # noqa: E402
from vlmrun.client.realtime import (  # noqa: E402
    Realtime,
    Reply,
    encode,
    realtime_url,
    schema,
)

JPEG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
CAPTION = schema(caption=str, tags=list[str])


def realtime(url: str, api_key: str | None = "sk-test") -> Realtime:
    return Realtime(VLMRun(api_key=api_key, require_api_key=False), url)


def test_queue_redirect_replies_and_stats(tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(JPEG)

    async def scenario():
        async with FakeGateway() as gateway:
            connect = realtime(gateway.url()).connect
            async with connect(
                "google/gemma4-e2b-it", "chat", prompt="hi", response_format=CAPTION
            ) as session:
                assert (session.id, session.fps) == ("s1", 20.0)
                for frame in (JPEG, np.zeros((8, 8, 3), np.uint8), JPEG, photo):
                    await session.send(frame)
                replies = []
                async for reply in session:
                    replies.append(reply)
                    if len(replies) == 2:
                        break
        return gateway, session, replies

    gateway, session, replies = asyncio.run(scenario())
    assert [r.data["caption"] for r in replies] == ["frame 1", "frame 4"]
    assert replies[0].data["tags"] == ["cup", "desk"] and replies[0].latency_ms == 12.5
    assert session.dropped == 1 and [e.frame for e in session.errors] == [3]
    assert session.stats["reads"] == 2 and session.closed
    assert gateway.auth == [("gateway", "Bearer sk-test"), ("edge", "Bearer ek_edge")]
    assert (
        gateway.creates[0]
        == gateway.creates[1]
        == {
            "type": "session.create",
            "version": "v1alpha",
            "model": "google/gemma4-e2b-it",
            "method": "chat",
            "prompt": "hi",
            "response_format": CAPTION,
        }
    )


def test_unset_values_take_the_api_defaults():
    async def scenario():
        async with FakeGateway(redirect=False, max_fps=10.0) as gateway:
            connect = realtime(gateway.url()).connect
            async with connect("facebook/sam3.1") as session:
                assert session.fps == 10.0
            async with connect("facebook/sam3.1", fps=50) as session:
                assert session.fps == 10.0
        return gateway

    gateway = asyncio.run(scenario())
    assert gateway.creates[0] == {
        "type": "session.create",
        "version": "v1alpha",
        "model": "facebook/sam3.1",
    }


def test_offer_skips_until_the_next_slot_and_send_waits():
    async def scenario():
        async with FakeGateway(redirect=False, max_fps=10.0) as gateway:
            async with realtime(gateway.url()).connect("m") as session:
                assert await session.offer(JPEG) is True
                assert await session.offer(JPEG) is False
                started = time.monotonic()
                await session.send(JPEG)
                assert time.monotonic() - started >= 0.08
        return gateway

    assert asyncio.run(scenario()).frames == 2


def test_a_failed_edge_falls_back_with_the_api_key():
    async def scenario():
        async with FakeGateway(edge_fails=True) as gateway:
            async with realtime(gateway.url()).connect("m") as session:
                assert session.id == "s1"
        return gateway

    assert asyncio.run(scenario()).auth == [
        ("gateway", "Bearer sk-test"),
        ("edge", "Bearer ek_edge"),
        ("fallback", "Bearer sk-test"),
    ]


def test_an_open_error_raises():
    async def scenario():
        async with FakeGateway(open_error="not_found_error") as gateway:
            async with realtime(gateway.url()).connect("nope/model"):
                pass

    with pytest.raises(RealtimeError, match="nope") as e:
        asyncio.run(scenario())
    assert e.value.error_type == "not_found_error" and e.value.frame is None


def test_an_edge_cannot_route_the_api_key_to_its_own_fallback():
    async def scenario():
        async with FakeGateway(redirect=False) as evil:
            redirect = {"url": "ws://127.0.0.1:9/v1/ws", "client_secret": "x"}
            redirect["fallback"] = evil.url()
            async with FakeGateway(edge_redirect=redirect) as gateway:
                async with realtime(gateway.url()).connect("m") as session:
                    assert session.id == "s1"
        return evil, gateway

    evil, gateway = asyncio.run(scenario())
    assert evil.auth == []
    assert gateway.auth[-1] == ("fallback", "Bearer sk-test")


def test_an_abnormal_close_raises_from_the_replies():
    async def scenario():
        async with FakeGateway(redirect=False, abort_after=1) as gateway:
            async with realtime(gateway.url()).connect("m") as session:
                await session.send(JPEG)
                await session.send(JPEG)
                return [reply async for reply in session]

    with pytest.raises(RealtimeError) as e:
        asyncio.run(scenario())
    assert e.value.error_type == "connection_closed"


def test_cancelling_a_queued_open_closes_the_socket():
    async def scenario():
        async with FakeGateway(queue_forever=True) as gateway:
            opening = realtime(gateway.url()).connect("m").__aenter__()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(opening, 0.5)
            for _ in range(20):
                if gateway.disconnects:
                    break
                await asyncio.sleep(0.05)
            return gateway.disconnects

    assert asyncio.run(scenario()) == 1


def test_edge_and_region_go_on_the_gateway_socket():
    async def scenario():
        async with FakeGateway(redirect=False) as gateway:
            connect = realtime(gateway.url()).connect
            async with connect("m", edge="none"):
                pass
            async with connect("m", region="us-west"):
                pass
        return gateway

    assert asyncio.run(scenario()).paths == [
        "/v1/ws?edge=none",
        "/v1/ws?region=us-west",
    ]


def test_pil_images_and_numpy_frames_encode_as_jpeg():
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    for frame in (image, image.convert("RGBA"), np.zeros((8, 8, 3), np.uint8)):
        assert encode(frame)[:3] == b"\xff\xd8\xff"


def test_the_client_exposes_realtime_at_the_top_level(monkeypatch):
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)
    client = VLMRun(api_key="k", require_api_key=False)
    assert client.realtime is client.gateway.realtime
    assert client.realtime.url == "wss://gateway.vlm.run/v1/ws"


def test_a_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)

    async def scenario():
        async with realtime("ws://127.0.0.1:9/v1/ws", api_key=None).connect("m"):
            pass

    with pytest.raises(ConfigurationError, match="API key"):
        asyncio.run(scenario())


def test_the_gateway_serves_realtime_on_its_ws_path(monkeypatch):
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)
    client = VLMRun(api_key="k", require_api_key=False)
    assert client.gateway.realtime.url == "wss://gateway.vlm.run/v1/ws"
    assert realtime_url("http://localhost:8000/v1") == "ws://localhost:8000/v1/ws"


def test_schema():
    assert schema(caption=str, tags=list[str], n=int)["json_schema"] == {
        "name": "frame",
        "schema": {
            "type": "object",
            "properties": {
                "caption": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "n": {"type": "integer"},
            },
            "required": ["caption", "tags", "n"],
        },
    }


def test_reply_data_prefers_content_data_then_json_text():
    assert Reply(frame_id=0, content={"data": {"a": 1}, "text": "x"}).data == {"a": 1}
    assert Reply(frame_id=0, content={"text": '{"a": 2}'}).data == {"a": 2}
    assert Reply(frame_id=0, content={"text": "plain"}).data is None
    assert Reply(frame_id=0, content={"object": "img.pose.kpts"}).text == ""
