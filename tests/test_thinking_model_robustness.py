"""Reasoning-model robustness, pinned against a local OpenAI-compatible server.

Thinking models (Qwen3, DeepSeek-R1, GLM, ...) are the most common local
deployment, and they break an LLM pipeline in ways a text-only model never
does. Four defects were found by driving the real binding against a real
Ollama-served model; each one has a test here:

A. The trace field has dialects. DeepSeek-style APIs emit ``reasoning_content``;
   Ollama emits ``reasoning``, which the OpenAI SDK only exposes through
   ``model_extra``. Reading one spelling dropped the trace for every model
   served by the other — the WebUI thinking panel never received a token.
B. A trace that consumes the whole ``max_tokens`` budget leaves ``content``
   empty with ``finish_reason="length"``. That outcome is deterministic, so
   retrying it re-buys the same full-budget generation just to fail identically.
C. Non-streaming wrapped a reasoning-only response in ``<think>...</think>``
   and returned it as a non-empty "answer", which then skipped validation and
   was cached as the query result.
D. A truncated extraction (cut-off JSON) was written to the LLM cache, so the
   partial payload was replayed on every later run even after the operator
   raised the token budget.

The server below speaks the OpenAI protocol to the real SDK rather than mocking
``AsyncOpenAI``, because defect A lives precisely in how the SDK surfaces an
unknown field.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from tenacity import RetryError, wait_none

from lightrag.base import QueryContextResult, QueryParam
from lightrag.exceptions import (
    EmptyTruncatedResponseError,
    ReasoningOnlyResponseError,
)
from lightrag.llm.openai import (
    InvalidResponseError,
    _reasoning_text,
    openai_complete_if_cache,
)
from lightrag.utils import (
    TruncatedResponse,
    is_reasoning_only_answer,
    is_truncated_response,
    reject_reasoning_only_answer,
    remove_think_tags,
    use_llm_func_with_cache,
)

pytestmark = pytest.mark.offline


# ──────────────────────────────────────────────
# A tiny OpenAI-compatible server driven by a per-test script
# ──────────────────────────────────────────────


class _Script:
    def __init__(self) -> None:
        self.message: dict = {"role": "assistant", "content": ""}
        self.finish_reason: str = "stop"
        self.usage: dict = {
            "prompt_tokens": 3,
            "completion_tokens": 5,
            "total_tokens": 8,
        }
        self.stream_deltas: list[dict] = []
        self.requests: list[dict] = []


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    script: _Script = _Script()

    def log_message(self, fmt, *args):  # keep pytest output clean
        pass

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        self.script.requests.append(json.loads(self.rfile.read(length) or b"{}"))

        if self.script.stream_deltas:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            for delta in self.script.stream_deltas:
                frame = {
                    "id": "fake",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            last = {
                "id": "fake",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "fake",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": self.script.finish_reason,
                    }
                ],
                "usage": self.script.usage,
            }
            self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self._json(
            {
                "id": "fake",
                "object": "chat.completion",
                "created": 0,
                "model": "fake",
                "choices": [
                    {
                        "index": 0,
                        "message": self.script.message,
                        "finish_reason": self.script.finish_reason,
                    }
                ],
                "usage": self.script.usage,
            }
        )


@pytest.fixture(scope="module")
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def script(fake_server):
    """A fresh script per test; also makes the binding's retries instant."""
    current = _Script()
    _Handler.script = current
    retrying = openai_complete_if_cache.retry
    original_wait = retrying.wait
    retrying.wait = wait_none()
    try:
        yield current
    finally:
        retrying.wait = original_wait


def _cause(exc: BaseException) -> BaseException:
    """The binding's retry decorator has no reraise, so an exhausted retry
    surfaces as tenacity.RetryError wrapping the real exception."""
    if isinstance(exc, RetryError):
        return exc.last_attempt.exception()
    return exc


async def _complete(base_url: str, **kwargs) -> str:
    return await openai_complete_if_cache(
        model="fake",
        prompt="say something",
        base_url=base_url,
        api_key="test-key",
        **kwargs,
    )


async def _stream(base_url: str, **kwargs) -> str:
    iterator = await _complete(base_url, stream=True, **kwargs)
    return "".join([part async for part in iterator])


# ──────────────────────────────────────────────
# A. The reasoning field has dialects
# ──────────────────────────────────────────────


class TestReasoningFieldDialects:
    class _Obj:
        def __init__(self, **extra):
            self.__dict__.update(extra)

    def test_reads_deepseek_style_attribute(self):
        assert _reasoning_text(self._Obj(reasoning_content="deep")) == "deep"

    def test_reads_ollama_style_attribute(self):
        assert _reasoning_text(self._Obj(reasoning="ollama")) == "ollama"

    def test_reads_sdk_model_extra(self):
        # What the OpenAI SDK produces for a field outside its schema.
        obj = self._Obj(model_extra={"reasoning": "extra"})
        assert _reasoning_text(obj) == "extra"

    def test_attribute_wins_over_extra_and_blank_is_ignored(self):
        obj = self._Obj(
            reasoning_content="",
            model_extra={"reasoning_content": "x", "reasoning": "y"},
        )
        assert _reasoning_text(obj) == "x"

    def test_absent_everywhere_is_empty(self):
        assert _reasoning_text(self._Obj(content="c")) == ""
        assert _reasoning_text(object()) == ""

    def test_ollama_reasoning_reaches_the_real_sdk_object(self, script, fake_server):
        """End to end through the SDK: `reasoning` is not a known field."""
        script.message = {
            "role": "assistant",
            "content": "the answer",
            "reasoning": "the trace",
        }

        async def run():
            return await _complete(fake_server)

        assert asyncio.run(run()) == "the answer"

    def test_streamed_ollama_reasoning_is_wrapped_in_think_tags(
        self, script, fake_server
    ):
        script.stream_deltas = [
            {"reasoning": "think "},
            {"reasoning": "more"},
            {"content": "answer"},
        ]

        async def run():
            return await _stream(fake_server, enable_cot=True)

        assert asyncio.run(run()) == "<think>think more</think>answer"

    def test_streamed_reasoning_is_dropped_when_cot_is_off(self, script, fake_server):
        script.stream_deltas = [{"reasoning": "think"}, {"content": "answer"}]

        async def run():
            return await _stream(fake_server, enable_cot=False)

        assert asyncio.run(run()) == "answer"


# ──────────────────────────────────────────────
# B/C. Empty content: name the cause, and retry only what a retry can fix
# ──────────────────────────────────────────────


class TestEmptyContent:
    def test_budget_consumed_by_reasoning_fails_after_one_request(
        self, script, fake_server
    ):
        """The exact shape a thinking model returns when max_tokens is too small."""
        script.message = {
            "role": "assistant",
            "content": "",
            "reasoning": "thinking...",
        }
        script.finish_reason = "length"
        script.usage = {
            "prompt_tokens": 100,
            "completion_tokens": 2048,
            "total_tokens": 2148,
        }

        async def run():
            with pytest.raises(EmptyTruncatedResponseError) as exc:
                await _complete(fake_server)
            return str(exc.value)

        message = asyncio.run(run())
        # Deterministic outcome: one request, not three full-budget generations.
        assert len(script.requests) == 1
        assert "finish_reason=length" in message
        assert "completion_tokens=2048" in message
        assert "budget consumed by reasoning" in message
        assert "OPENAI_LLM_MAX_TOKENS" in message
        assert "OPENAI_LLM_REASONING_EFFORT=none" in message

    def test_empty_length_without_reasoning_is_also_not_retried(
        self, script, fake_server
    ):
        script.message = {"role": "assistant", "content": ""}
        script.finish_reason = "length"

        async def run():
            with pytest.raises(EmptyTruncatedResponseError) as exc:
                await _complete(fake_server)
            return str(exc.value)

        message = asyncio.run(run())
        assert len(script.requests) == 1
        assert "budget consumed by reasoning" not in message
        assert "generation hit the token limit" in message

    def test_reasoning_only_with_a_normal_finish_stays_retryable(
        self, script, fake_server
    ):
        script.message = {
            "role": "assistant",
            "content": "",
            "reasoning_content": "a trace",
        }

        async def run():
            with pytest.raises((InvalidResponseError, RetryError)) as exc:
                await _complete(fake_server)
            return str(_cause(exc.value))

        message = asyncio.run(run())
        # A sampling artifact: a fresh attempt can genuinely fix it.
        assert len(script.requests) == 3
        assert "reasoning-only output" in message
        assert "disabling thinking mode" in message

    def test_genuinely_empty_response_is_retryable(self, script, fake_server):
        script.message = {"role": "assistant", "content": ""}

        async def run():
            with pytest.raises((InvalidResponseError, RetryError)) as exc:
                await _complete(fake_server)
            return str(_cause(exc.value))

        message = asyncio.run(run())
        assert len(script.requests) == 3
        assert "model produced no output" in message

    def test_reasoning_is_never_returned_on_the_non_streaming_path(
        self, script, fake_server
    ):
        """Defect C: <think>…</think> with nothing after it used to come back as the answer."""
        script.message = {
            "role": "assistant",
            "content": "the answer",
            "reasoning_content": "the trace",
        }

        async def run():
            return await _complete(fake_server, enable_cot=True)

        assert asyncio.run(run()) == "the answer"


# ──────────────────────────────────────────────
# D. Truncation marker, and what the cache layer does with it
# ──────────────────────────────────────────────


class TestTruncatedResponse:
    def test_partial_content_is_returned_and_flagged(self, script, fake_server):
        script.message = {
            "role": "assistant",
            "content": '{"entities": [{"entity_name": "Tru',
        }
        script.finish_reason = "length"

        async def run():
            return await _complete(fake_server)

        result = asyncio.run(run())
        assert isinstance(result, TruncatedResponse)
        assert is_truncated_response(result)
        # Still an ordinary string for every downstream consumer.
        assert result.startswith('{"entities"')
        assert len(result) == len('{"entities": [{"entity_name": "Tru')

    def test_complete_response_carries_no_marker(self, script, fake_server):
        script.message = {"role": "assistant", "content": "complete"}

        async def run():
            return await _complete(fake_server)

        assert type(asyncio.run(run())) is str

    def test_remove_think_tags_preserves_the_marker(self):
        assert isinstance(
            remove_think_tags(TruncatedResponse("<think>x</think>")), TruncatedResponse
        )
        assert remove_think_tags(TruncatedResponse("<think>x</think>")) == ""
        assert type(remove_think_tags("<think>x</think> tail")) is str

    def test_remove_think_tags_keeps_text_before_a_think_block(self):
        assert remove_think_tags("head <think>x</think> tail") == "head  tail"

    def test_remove_think_tags_drops_an_orphan_closing_tag(self):
        assert remove_think_tags("mid trace</think>answer") == "answer"


class _KV:
    """The three things the cache helpers need from a KV store."""

    def __init__(self, config: dict):
        self.data: dict = {}
        self.global_config = config

    async def get_by_id(self, key):
        return self.data.get(key)

    async def upsert(self, payload):
        self.data.update(payload)


def _extract_cache():
    return _KV({"enable_llm_cache_for_entity_extract": True})


class TestExtractionCache:
    def test_truncated_extraction_is_returned_but_not_cached(self):
        truncated = TruncatedResponse(
            '("entity"<|#|>"Truncated"<|#|>"concept"<|#|>"desc")\n<|COMPLETE|>'
        )
        collector = []
        kv = _extract_cache()

        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return truncated

            return await use_llm_func_with_cache(
                "prompt",
                llm,
                llm_response_cache=kv,
                chunk_id="chunk-1",
                cache_keys_collector=collector,
            )

        result, _ = asyncio.run(run())
        # The partial output still reaches the parser (it may salvage a record),
        # but it must not be persisted, and no reference may point at it.
        assert result == truncated
        assert kv.data == {}
        assert collector == []

    def test_reasoning_only_trace_raises_through_the_cache_layer(self):
        """Non-empty before think-tag removal, empty after — invisible to the binding."""
        payload = TruncatedResponse("<think>only a trace</think>")
        kv = _extract_cache()

        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return payload

            with pytest.raises(EmptyTruncatedResponseError) as exc:
                await use_llm_func_with_cache("prompt", llm, llm_response_cache=kv)
            return str(exc.value)

        message = asyncio.run(run())
        assert "after think-tag removal" in message
        assert "budget consumed by reasoning" in message
        assert kv.data == {}

    def test_unclosed_trace_is_returned_for_the_parser_to_reject(self):
        """A trace cut off before its closing tag: nothing usable, but not empty.

        Same as upstream: the extraction parser rejects it as malformed output,
        which is the honest report — the rejection here is for "empty", and
        this string is not empty.
        """
        payload = TruncatedResponse("<think>only a trace, cut off mid-sentence")

        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return payload

            result, _ = await use_llm_func_with_cache(
                "prompt", llm, llm_response_cache=_extract_cache()
            )
            return result

        assert asyncio.run(run()) == payload

    def test_untruncated_reasoning_only_extraction_is_empty_and_not_cached(self):
        kv = _extract_cache()

        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return "<think>a complete trace</think>"

            result, _ = await use_llm_func_with_cache(
                "prompt", llm, llm_response_cache=kv
            )
            return result

        assert asyncio.run(run()) == ""
        assert kv.data == {}

    def test_normal_extraction_is_cached(self):
        kv = _extract_cache()

        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return '("entity"<|#|>"A"<|#|>"concept"<|#|>"d")'

            result, _ = await use_llm_func_with_cache(
                "prompt", llm, llm_response_cache=kv
            )
            return result

        assert asyncio.run(run())
        assert len(kv.data) == 1

    def test_the_no_cache_path_reports_the_same_empty_truncation(self):
        async def run():
            async def llm(prompt, system_prompt=None, **kwargs):
                return TruncatedResponse("<think>trace and nothing else</think>")

            with pytest.raises(EmptyTruncatedResponseError):
                await use_llm_func_with_cache("prompt", llm, llm_response_cache=None)

        asyncio.run(run())


# ──────────────────────────────────────────────
# C. A reasoning trace is not an answer
# ──────────────────────────────────────────────


class _AsyncGen:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class TestReasoningOnlyAnswer:
    @pytest.mark.parametrize(
        "response,raises",
        [
            ("<think>just a trace</think>", ReasoningOnlyResponseError),
            ("<think>unclosed trace", ReasoningOnlyResponseError),
            (TruncatedResponse("<think>a trace</think>"), EmptyTruncatedResponseError),
        ],
    )
    def test_trace_with_no_answer_is_rejected(self, response, raises):
        with pytest.raises(raises):
            reject_reasoning_only_answer(response)

    @pytest.mark.parametrize(
        "response",
        [
            "<think>a trace</think>the actual answer",
            "plain answer",
            TruncatedResponse("partial but real answer"),
            "",
            _AsyncGen(),  # a streaming iterator is never inspected
        ],
    )
    def test_everything_else_passes(self, response):
        reject_reasoning_only_answer(response)

    def test_is_reasoning_only_answer_never_raises_on_odd_input(self):
        assert is_reasoning_only_answer(None) is False
        assert is_reasoning_only_answer(123) is False


class _CharTokenizer:
    def encode(self, content):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


async def _no_context(*args, **kwargs):
    return QueryContextResult(context="CONTEXT", raw_data={"data": {}})


def _patch_query(monkeypatch, answer):
    """Drive kg_query straight to its answer step with a scripted LLM."""
    from lightrag import operate

    calls: list[int] = []

    async def fake_answer(*args, **kwargs):
        calls.append(1)
        return answer() if callable(answer) else answer

    monkeypatch.setattr(operate, "_build_query_context", _no_context)
    monkeypatch.setattr(operate, "_role_llm_func", lambda config, role: fake_answer)
    config = {"tokenizer": _CharTokenizer(), "addon_params": {}}
    param = QueryParam(
        mode="mix", stream=False, hl_keywords=["架构"], ll_keywords=["接入层"]
    )
    return operate, calls, param, config


class TestQueryPaths:
    def test_kg_query_rejects_a_reasoning_only_answer_and_caches_nothing(
        self, monkeypatch
    ):
        operate, calls, param, config = _patch_query(
            monkeypatch, "<think>thinking about it</think>"
        )
        kv = _KV({"enable_llm_cache": True})

        async def run():
            with pytest.raises(ReasoningOnlyResponseError):
                await operate.kg_query(
                    "系统架构是什么",
                    None,
                    None,
                    None,
                    None,
                    param,
                    config,
                    hashing_kv=kv,
                )

        asyncio.run(run())
        assert len(calls) == 1
        assert kv.data == {}, "a rejected answer must not become the cached result"

    def test_kg_query_returns_and_caches_a_real_answer(self, monkeypatch):
        operate, calls, param, config = _patch_query(monkeypatch, "a real answer")
        kv = _KV({"enable_llm_cache": True})

        async def run():
            return await operate.kg_query(
                "系统架构是什么", None, None, None, None, param, config, hashing_kv=kv
            )

        result = asyncio.run(run())
        assert "a real answer" in result.content
        assert len(kv.data) == 1

    def test_kg_query_does_not_cache_a_truncated_answer(self, monkeypatch):
        operate, calls, param, config = _patch_query(
            monkeypatch, TruncatedResponse("an answer cut off mid-sent")
        )
        kv = _KV({"enable_llm_cache": True})

        async def run():
            return await operate.kg_query(
                "系统架构是什么", None, None, None, None, param, config, hashing_kv=kv
            )

        result = asyncio.run(run())
        assert "an answer cut off" in result.content
        assert kv.data == {}, "a cut-off answer must not be replayed for this query"

    def test_a_stale_reasoning_only_cache_entry_is_regenerated(self, monkeypatch):
        """Entries written before the guard existed must not replay forever."""
        answer = {"value": "the original answer"}
        operate, calls, param, config = _patch_query(
            monkeypatch, lambda: answer["value"]
        )
        kv = _KV({"enable_llm_cache": True})

        async def run():
            first = await operate.kg_query(
                "系统架构是什么", None, None, None, None, param, config, hashing_kv=kv
            )
            # Age the entry into the shape the guard was added for.
            for entry in kv.data.values():
                entry["return"] = "<think>stale trace with no answer</think>"
            answer["value"] = "the regenerated answer"
            second = await operate.kg_query(
                "系统架构是什么", None, None, None, None, param, config, hashing_kv=kv
            )
            return first.content, second.content

        first, second = asyncio.run(run())
        assert "the original answer" in first
        assert "the regenerated answer" in second
        assert len(calls) == 2, "the stale entry must be treated as a miss"

    def test_bypass_treats_a_truncated_string_as_non_streaming(self, tmp_path):
        """`type(response) is str` misclassified the str subclass as an iterator."""
        from lightrag.lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc, Tokenizer
        import numpy as np

        async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
            return TruncatedResponse("a truncated bypass answer")

        async def embed(texts):
            return np.ones((len(texts), 8), dtype=np.float32)

        async def run():
            rag = LightRAG(
                working_dir=str(tmp_path / "rag"),
                workspace="bypass-truncated",
                llm_model_func=llm,
                embedding_func=EmbeddingFunc(
                    embedding_dim=8, max_token_size=8192, func=embed
                ),
                tokenizer=Tokenizer("t", _CharTokenizer()),
            )
            try:
                await rag.initialize_storages()
                result = await rag.aquery_llm(
                    "any question at all", param=QueryParam(mode="bypass", stream=False)
                )
                return result
            finally:
                await rag.finalize_storages()

        result = asyncio.run(run())
        assert result["llm_response"]["is_streaming"] is False
        assert result["llm_response"]["content"] == "a truncated bypass answer"
        assert result["llm_response"]["response_iterator"] is None


# ──────────────────────────────────────────────
# Summaries: never merge a group of descriptions into nothing
# ──────────────────────────────────────────────


class TestSummaryFallback:
    @staticmethod
    def _config(context_size: int = 200, calls: list | None = None) -> dict:
        async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
            if calls is not None:
                calls.append(prompt)
            return ""

        return {
            "tokenizer": _CharTokenizer(),
            "llm_model_func": llm,
            "addon_params": {},
            "summary_length_recommended": 100,
            "summary_context_size": context_size,
            "summary_max_tokens": 200,
            "force_llm_summary_on_merge": 0,
            "embedding_token_limit": None,
        }

    def test_final_summary_keeps_the_descriptions_when_the_llm_returns_nothing(self):
        from lightrag import operate
        from lightrag.constants import GRAPH_FIELD_SEP

        calls: list = []

        async def run():
            return await operate._handle_entity_relation_summary(
                "Entity",
                "订单服务",
                ["处理订单创建", "依赖用户服务鉴权"],
                GRAPH_FIELD_SEP,
                self._config(calls=calls),
            )

        description, llm_used = asyncio.run(run())
        assert len(calls) == 1, "the LLM must actually have been asked"
        assert description
        assert "处理订单创建" in description and "依赖用户服务鉴权" in description
        # The returned text is the raw fragments, not an LLM product.
        assert llm_used is False

    def test_reduce_phase_keeps_a_fragment_instead_of_dropping_the_group(self):
        from lightrag import operate
        from lightrag.constants import GRAPH_FIELD_SEP

        descriptions = [f"描述内容第{i}段，包含足够长度以触发分组" for i in range(6)]

        async def run():
            return await operate._handle_entity_relation_summary(
                "Entity",
                "订单服务",
                descriptions,
                GRAPH_FIELD_SEP,
                self._config(context_size=60),
            )

        description, _ = asyncio.run(run())
        assert description, "an entity must never end up with an erased description"
        assert any(fragments in description for fragments in descriptions)


@pytest.mark.offline
class TestInlineReasoningIsStrippedFromAnswers:
    """A trace inline in ``content`` must not reach the user as the answer.

    ``reject_reasoning_only_answer`` only rejects an answer that is NOTHING but
    reasoning. A model that thinks inline and then answers passes that check,
    so the trace was returned — and cached — as part of the answer: thousands
    of characters of the model talking to itself before the real text, served
    identically on every later query because the cache held it too.
    """

    def test_paired_trace_is_removed(self):
        from lightrag.utils import strip_inline_reasoning

        assert (
            strip_inline_reasoning("intro <think>x</think>Conclusion.")
            == "intro Conclusion."
        )
        assert strip_inline_reasoning("<think>x</think>Answer.") == "Answer."
        assert (
            strip_inline_reasoning("<think>x</think>") == "<think>x</think>"
        )  # left for the reject check

    def test_a_leading_orphan_close_is_treated_as_a_trace(self):
        from lightrag.utils import strip_inline_reasoning

        # What a streamed trace leaves once its leading frames were consumed.
        assert strip_inline_reasoning("</think>Answer.") == "Answer."

    def test_prose_that_merely_mentions_the_marker_survives(self):
        from lightrag.utils import strip_inline_reasoning

        # ``remove_think_tags`` deletes everything up to the first close tag, so
        # it must not run on an answer that only talks about the marker.
        for text in (
            "Answer.",
            "",
            "no markup at all",
            "a < b and c > d",
            "the docs say </think> closes a block",
            "参考 [1] 与 [2] 的结论。",
        ):
            assert strip_inline_reasoning(text) == text, text

    def test_truncation_marker_survives(self):
        from lightrag.utils import (
            TruncatedResponse,
            is_truncated_response,
            strip_inline_reasoning,
        )

        cleaned = strip_inline_reasoning(
            TruncatedResponse("<think>trace</think>Answer.")
        )
        assert cleaned == "Answer."
        assert is_truncated_response(cleaned)

    def test_a_stream_is_passed_through(self):
        from lightrag.utils import strip_inline_reasoning

        iterator = (piece for piece in ["a", "b"])
        assert strip_inline_reasoning(iterator) is iterator

    def test_an_answer_that_would_vanish_is_kept(self):
        """Never turn a non-empty answer into an empty one here."""
        from lightrag.utils import strip_inline_reasoning

        only_trace = "a.</think>"
        assert strip_inline_reasoning(only_trace) == only_trace
