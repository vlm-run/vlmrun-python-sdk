"""VLM Run OpenAI-compatible model gateway resource.

The gateway (``https://gateway.vlm.run/v1``) exposes an OpenAI-compatible
surface for third-party OCR / vision-language models (e.g. ``glm-ocr``,
``paddle-ocrv6``, ``qwen3.6-0.8b``). It authenticates with the same
``VLMRUN_API_KEY`` used everywhere else in the SDK.

This mirrors the :class:`~vlmrun.client.agent.Agent` completions pattern:
we point the OpenAI SDK at ``{gateway_url}/openai`` and reuse the familiar
chat-completions / models interface.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, List, Optional

from vlmrun.constants import gateway_base_url
from vlmrun.common.dependencies import require_openai
from vlmrun.types.abstract import VLMRunProtocol

# Re-export for CLI/tests that patch gateway._require_openai.
_require_openai = require_openai


class Gateway:
    """OpenAI-compatible model gateway resource for VLM Run.

    Provides access to third-party OCR / VLM models hosted behind the VLM Run
    gateway using the standard OpenAI chat-completions and models interfaces.

    Attributes:
        base_url: Gateway base URL (defaults to the ``VLMRUN_GATEWAY_BASE_URL``
            env var, then ``VLMRUN_GATEWAY_URL``, then
            ``https://gateway.vlm.run/v1``).
    """

    def __init__(
        self, client: "VLMRunProtocol", base_url: Optional[str] = None
    ) -> None:
        """Initialize the Gateway resource.

        Args:
            client: VLM Run API client instance (provides the API key).
            base_url: Optional gateway base URL override. Falls back to the
                ``VLMRUN_GATEWAY_BASE_URL`` environment variable, then the older
                ``VLMRUN_GATEWAY_URL``, then :data:`DEFAULT_GATEWAY_URL`.
        """
        self._client = client
        self._base_url = gateway_base_url(base_url)

    @property
    def base_url(self) -> str:
        """Gateway base URL (without trailing slash)."""
        return self._base_url.rstrip("/")

    @property
    def openai_base_url(self) -> str:
        """OpenAI-compatible base URL used by the OpenAI SDK."""
        return f"{self.base_url}/openai"

    def _timeout(self) -> Optional[float]:
        # Gateway calls (especially multi-page PDF OCR) routinely exceed the
        # client's 120s default, so raise the floor to 600s — but only when the
        # user is still at that default. An explicit timeout (whether a longer
        # deadline or a shorter fail-fast) is theirs to keep.
        timeout = self._client.timeout
        if timeout is None:
            return None
        if timeout == 120.0:
            return 600.0
        return timeout

    def _openai_api_key(self) -> str:
        """API key for the OpenAI SDK (empty string when unset)."""
        return self._client.api_key or ""

    @cached_property
    def _openai(self):
        """Synchronous OpenAI client pointed at the gateway."""
        openai = _require_openai()
        return openai.OpenAI(
            api_key=self._openai_api_key(),
            base_url=self.openai_base_url,
            timeout=self._timeout(),
            max_retries=self._client.max_retries,
        )

    @cached_property
    def _async_openai(self):
        """Asynchronous OpenAI client pointed at the gateway."""
        openai = _require_openai()
        return openai.AsyncOpenAI(
            api_key=self._openai_api_key(),
            base_url=self.openai_base_url,
            timeout=self._timeout(),
            max_retries=self._client.max_retries,
        )

    @cached_property
    def completions(self):
        """OpenAI-compatible chat completions interface (synchronous).

        Example:
            ```python
            from vlmrun import VLMRun

            client = VLMRun()
            response = client.gateway.completions.create(
                model="glm-ocr",
                messages=[{"role": "user", "content": [
                    {"type": "document_url", "document_url": {"url": "data:application/pdf;base64,..."}},
                ]}],
            )
            ```

        Raises:
            DependencyError: If the ``openai`` package is not installed.

        Returns:
            OpenAI Completions object configured for the VLM Run gateway.
        """
        return self._openai.chat.completions

    @cached_property
    def async_completions(self):
        """OpenAI-compatible chat completions interface (asynchronous).

        Raises:
            DependencyError: If the ``openai`` package is not installed.

        Returns:
            OpenAI AsyncCompletions object configured for the VLM Run gateway.
        """
        return self._async_openai.chat.completions

    @cached_property
    def embeddings(self):
        """OpenAI-compatible embeddings interface (synchronous).

        Note:
            Multimodal input nests content parts one level deeper than plain
            text: ``input`` is a list whose items are either a string or a
            *list* of content parts.

        Example:
            ```python
            from vlmrun.client import VLMRun

            client = VLMRun()
            response = client.gateway.embeddings.create(
                model="qwen/qwen3-vl-embedding-2b",
                input=[[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]],
            )
            ```

        Raises:
            DependencyError: If the ``openai`` package is not installed.

        Returns:
            OpenAI Embeddings object configured for the VLM Run gateway.
        """
        return self._openai.embeddings

    @cached_property
    def transcriptions(self):
        """OpenAI-compatible audio transcriptions interface (synchronous).

        Example:
            ```python
            from vlmrun.client import VLMRun

            client = VLMRun()
            with open("clip.mp3", "rb") as fh:
                response = client.gateway.transcriptions.create(
                    model="nvidia/parakeet-tdt-0.6b-v3", file=fh
                )
            ```

        Raises:
            DependencyError: If the ``openai`` package is not installed.

        Returns:
            OpenAI Transcriptions object configured for the VLM Run gateway.
        """
        return self._openai.audio.transcriptions

    @cached_property
    def systemone(self):
        """System One decisions served beside this gateway's OpenAI routes.

        The route speaks TypeSafe's Jev contract rather than OpenAI's, so it is
        driven by the official ``typesafe-sdk`` client instead of the OpenAI
        SDK used by :attr:`completions`.

        Example:
            ```python
            from vlmrun import VLMRun

            client = VLMRun()
            result = client.gateway.systemone.decide(
                state="I was charged twice",
                questions=[{"id": "billing", "type": "noul"}],
            )
            ```

        Raises:
            DependencyError: If the ``typesafe-sdk`` package is not installed
                (``pip install vlmrun[typesafe]``), raised on first use.

        Returns:
            SystemOne resource pointed at this gateway's ``/typesafe`` prefix.
        """
        from vlmrun.client.systemone import SystemOne

        return SystemOne(
            self._client,
            gateway_url=self.base_url,
            timeout=self._client.timeout,
        )

    @cached_property
    def realtime(self):
        """Realtime API sessions on this gateway's ``/ws`` socket.

        Example:
            ```python
            from PIL import Image
            from vlmrun.client import VLMRun

            client = VLMRun()
            async with client.realtime.connect("roboflow/rfdetr-large") as session:
                await session.send(Image.open("frame.jpg"))
                reply = await anext(aiter(session))
            ```

        Raises:
            DependencyError: If ``websockets`` is not installed
                (``pip install vlmrun[realtime]``), raised on connect.

        Returns:
            Realtime resource pointed at ``{gateway}/ws``.
        """
        from vlmrun.client.realtime import Realtime, realtime_url

        return Realtime(self._client, url=realtime_url(self.base_url))

    def models(self) -> List[Any]:
        """List models available on the gateway.

        Returns the raw OpenAI ``Model`` objects. Gateway models carry extra
        metadata (input/output pricing, modality support, etc.) beyond the
        standard OpenAI fields; those are preserved on each object's
        ``model_extra``.

        Raises:
            DependencyError: If the ``openai`` package is not installed.

        Returns:
            List of OpenAI ``Model`` objects.
        """
        return list(self._openai.models.list())

    def health(self) -> bool:
        """Check gateway liveness.

        Attempts a ``GET {gateway}/health`` request and falls back to listing
        models as a liveness probe if no dedicated health endpoint responds.

        Returns:
            True if the gateway is reachable and authenticated, else False.
        """
        import requests

        headers = {}
        if self._client.api_key:
            headers["Authorization"] = f"Bearer {self._client.api_key}"
        try:
            resp = requests.get(
                f"{self.base_url}/health", headers=headers, timeout=30.0
            )
        except Exception:
            # No dedicated health route reachable — fall back to a real call.
            try:
                self.models()
                return True
            except Exception:
                return False

        if resp.status_code == 404:
            try:
                self.models()
                return True
            except Exception:
                return False
        return resp.is_success
