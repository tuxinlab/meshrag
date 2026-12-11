from __future__ import annotations

import httpx
from typing import Literal


class APIStatusError(Exception):
    """Raised when an API response has a status code of 4xx or 5xx."""

    response: httpx.Response
    status_code: int
    request_id: str | None

    def __init__(
        self, message: str, *, response: httpx.Response, body: object | None
    ) -> None:
        super().__init__(message, response.request, body=body)
        self.response = response
        self.status_code = response.status_code
        self.request_id = response.headers.get("x-request-id")


class APIConnectionError(Exception):
    def __init__(
        self, *, message: str = "Connection error.", request: httpx.Request
    ) -> None:
        super().__init__(message, request, body=None)


class BadRequestError(APIStatusError):
    status_code: Literal[400] = 400  # pyright: ignore[reportIncompatibleVariableOverride]


class AuthenticationError(APIStatusError):
    status_code: Literal[401] = 401  # pyright: ignore[reportIncompatibleVariableOverride]


class PermissionDeniedError(APIStatusError):
    status_code: Literal[403] = 403  # pyright: ignore[reportIncompatibleVariableOverride]


class NotFoundError(APIStatusError):
    status_code: Literal[404] = 404  # pyright: ignore[reportIncompatibleVariableOverride]


class ConflictError(APIStatusError):
    status_code: Literal[409] = 409  # pyright: ignore[reportIncompatibleVariableOverride]


class UnprocessableEntityError(APIStatusError):
    status_code: Literal[422] = 422  # pyright: ignore[reportIncompatibleVariableOverride]


class RateLimitError(APIStatusError):
    status_code: Literal[429] = 429  # pyright: ignore[reportIncompatibleVariableOverride]


class APITimeoutError(APIConnectionError):
    def __init__(self, request: httpx.Request) -> None:
        super().__init__(message="Request timed out.", request=request)


class StorageNotInitializedError(RuntimeError):
    """Raised when storage operations are attempted before initialization."""

    def __init__(self, storage_type: str = "Storage"):
        super().__init__(
            f"{storage_type} not initialized. Please ensure proper initialization:\n"
            f"\n"
            f"  rag = LightRAG(...)\n"
            f"  await rag.initialize_storages()  # Required - auto-initializes pipeline_status\n"
            f"\n"
            f"See: https://github.com/tuxinlab/meshrag#important-initialization-requirements"
        )


class PipelineNotInitializedError(KeyError):
    """Raised when pipeline status is accessed before initialization."""

    def __init__(self, namespace: str = ""):
        msg = (
            f"Pipeline namespace '{namespace}' not found.\n"
            f"\n"
            f"Pipeline status should be auto-initialized by initialize_storages().\n"
            f"If you see this error, please ensure:\n"
            f"\n"
            f"  1. You called await rag.initialize_storages()\n"
            f"  2. For multi-workspace setups, each LightRAG instance was properly initialized\n"
            f"\n"
            f"Standard initialization:\n"
            f"  rag = LightRAG(workspace='your_workspace')\n"
            f"  await rag.initialize_storages()  # Auto-initializes pipeline_status\n"
            f"\n"
            f"If you need manual control (advanced):\n"
            f"  from lightrag.kg.shared_storage import initialize_pipeline_status\n"
            f"  await initialize_pipeline_status(workspace='your_workspace')"
        )
        super().__init__(msg)


class PipelineCancelledException(Exception):
    """Raised when pipeline processing is cancelled by user request."""

    def __init__(self, message: str = "User cancelled"):
        super().__init__(message)
        self.message = message


class GraphWriteBusyError(RuntimeError):
    """An admin graph write gave up waiting for the ingestion pipeline.

    The single-writer graph backends (NetworkX) cannot accept an admin mutation
    while the pipeline holds its in-memory batch: the admin commit would make
    the pipeline's next read reload from disk and silently drop the merge it had
    already applied. The admin write therefore waits for the pipeline to go
    idle, and raises this once that wait exceeds its budget. Retryable — the
    caller should ask the user to try again after ingestion finishes.
    """


class IndexFlushError(RuntimeError):
    """A storage backend did not make a commit durable.

    ``index_done_callback`` reports that in two ways: by raising, or by
    returning ``False`` when it declined the commit (another process
    published first, or a recovery reload is still owed). Both mean the
    mutations the commit was supposed to publish are not on disk, so the
    caller must not report success: a document must not stay PROCESSED, and
    an admin write must not answer 200.

    Carries the storage class name and namespace so the failure names the
    store; the underlying error is kept as ``__cause__``.
    """

    def __init__(self, storage_name: str, namespace: str, cause: BaseException):
        self.storage_name = storage_name
        self.namespace = namespace
        super().__init__(f"{storage_name}[{namespace}] index flush failed: {cause}")


class EmptyTruncatedResponseError(RuntimeError):
    """A token-limit-truncated LLM response that carried nothing usable.

    Two raise surfaces share it:

    - the provider binding, when the response is empty and the finish reason is
      the output token limit — the shape a thinking model returns when its
      reasoning trace consumes the whole ``max_tokens`` budget before any
      content is emitted;
    - ``use_llm_func_with_cache``, for the case no binding can see: the trace
      arrives inline as ``<think>...</think>`` with no answer after it, which is
      NON-empty at the binding's own check and visibly empty only after
      ``remove_think_tags``.

    Deliberately absent from the binding's retry predicate, unlike the retryable
    response-validity errors: hitting the token limit is a property of the
    prompt and the configured output budget, so re-running the same call
    re-buys the same full-budget generation just to fail identically. With a
    reasoning model that generation can take minutes. Failing once is what
    stops an empty knowledge graph from being indexed and reported as success.
    """


class ReasoningOnlyResponseError(RuntimeError):
    """A query answer that carried a reasoning trace and no answer text.

    A ``<think>...</think>`` trace with nothing after it is a NON-empty string,
    so it would otherwise be returned — and cached — as the answer. Raised for
    the sources no binding check sees: inline ``<think>`` in ``content``, custom
    LLM functions. The token-limit variant raises
    :class:`EmptyTruncatedResponseError` instead.
    """


class ChunkTokenLimitExceededError(ValueError):
    """Raised when a chunk exceeds the configured token limit."""

    def __init__(
        self,
        chunk_tokens: int,
        chunk_token_limit: int,
        chunk_preview: str | None = None,
    ) -> None:
        preview = chunk_preview.strip() if chunk_preview else None
        truncated_preview = preview[:80] if preview else None
        preview_note = f" Preview: '{truncated_preview}'" if truncated_preview else ""
        message = (
            f"Chunk token length {chunk_tokens} exceeds chunk_token_size {chunk_token_limit}."
            f"{preview_note}"
        )
        super().__init__(message)
        self.chunk_tokens = chunk_tokens
        self.chunk_token_limit = chunk_token_limit
        self.chunk_preview = truncated_preview


class DataMigrationError(Exception):
    """Raised when data migration from legacy collection/table fails."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class CircuitBreakerOpenError(Exception):
    """PostgreSQL 断路器打开时抛出，表示连接不可用，快速失败不做重试。"""

    def __init__(
        self,
        state: str,
        failure_count: int,
        recovery_timeout: float,
    ):
        self.state = state
        self.failure_count = failure_count
        self.recovery_timeout = recovery_timeout
        super().__init__(
            f"PostgreSQL circuit breaker is {state}. "
            f"Consecutive failures: {failure_count}. "
            f"Requests will be retried after {recovery_timeout:.1f}s recovery timeout."
        )


class BlocksSidecarCorruptError(ValueError):
    """Raised when a ``*.blocks.jsonl`` sidecar has invalid encoding or rows.

    Invalid JSON or UTF-8, or a content row without a string ``content`` field,
    mean the parse-time structure of the document is damaged. Paragraph-semantic
    chunking raises this instead of chunking the rows that still parse (which
    would silently lose the damaged row's text) or degrading to another strategy
    (which is recorded nowhere). The pipeline marks the document FAILED.

    Retrying does not help: a pre-parsed document reuses its existing sidecar.
    The document must be deleted and uploaded again so the parser regenerates it.
    """

    def __init__(
        self,
        blocks_path: str,
        reason: str,
        line_number: int | None = None,
    ) -> None:
        line_note = f" at line {line_number}" if line_number is not None else ""
        super().__init__(
            f"blocks.jsonl at {blocks_path} is corrupt{line_note}: {reason}. "
            "Paragraph-semantic chunking cannot use a damaged sidecar; delete "
            "the document and upload it again to regenerate it."
        )
        self.blocks_path = blocks_path
        self.reason = reason
        self.line_number = line_number
