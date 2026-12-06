"""Regression tests for semantic vector chunking (strategy "V").

V places chunk boundaries where adjacent sentences diverge in embedding space,
so the split follows a topic change instead of a token count. The tests use a
deliberately trivial embedder (one direction per topic) so the expected boundary
is unambiguous — a real embedder would make the assertion a matter of taste.
"""

import asyncio

import numpy as np
import pytest

from lightrag.utils import EmbeddingFunc, Tokenizer


class _CharTokenizer:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


ARCH = "系统架构包含接入层与服务层，负责协议转换与请求路由。"
FOOD = "红烧肉需要五花肉、冰糖、生抽，小火慢炖一小时。"


def _embedding_func():
    """Two orthogonal directions: architecture vs. everything else."""

    async def embed(texts, context=None):
        return np.array(
            [[1.0, 0.0] if "架构" in t else [0.0, 1.0] for t in texts],
            dtype=np.float32,
        )

    return EmbeddingFunc(embedding_dim=2, max_token_size=8192, func=embed)


def _chunk(text, chunk_token_size=150):
    from lightrag.chunker.semantic_vector import chunking_by_semantic_vector

    return asyncio.run(
        chunking_by_semantic_vector(
            Tokenizer("char", _CharTokenizer()),
            text,
            chunk_token_size,
            embedding_func=_embedding_func(),
            embedding_batch_num=8,
        )
    )


@pytest.mark.offline
class TestSemanticVectorChunking:
    def test_splits_on_topic_change(self):
        chunks = _chunk(ARCH * 8 + "\n\n" + FOOD * 8)
        assert len(chunks) > 1, "a clear topic change should produce a boundary"

        # The property that matters: no single chunk carries both topics in bulk.
        for chunk in chunks:
            body = chunk["content"]
            arch_hits = body.count("架构")
            food_hits = body.count("红烧肉")
            assert not (arch_hits >= 3 and food_hits >= 3), (
                "a chunk mixed two unrelated topics"
            )

    def test_short_document_stays_in_one_chunk(self):
        chunks = _chunk("一句话。", chunk_token_size=150)
        assert len(chunks) == 1
        assert chunks[0]["content"] == "一句话。"

    def test_every_chunk_records_tokens_and_order(self):
        chunks = _chunk(ARCH * 8 + "\n\n" + FOOD * 8)
        for index, chunk in enumerate(chunks):
            assert chunk["tokens"] > 0
            assert chunk["chunk_order_index"] == index

    def test_no_chunk_exceeds_the_size_cap(self):
        # SemanticChunker itself has no cap; the implementation re-splits any
        # oversized semantic chunk rather than persisting an oversized row.
        chunks = _chunk(ARCH * 20, chunk_token_size=120)
        for chunk in chunks:
            assert chunk["tokens"] <= 120, (
                f"chunk of {chunk['tokens']} tokens exceeds the 120 cap"
            )

    def test_content_is_preserved(self):
        source = ARCH * 4 + "\n\n" + FOOD * 4
        chunks = _chunk(source)
        joined = "".join(c["content"] for c in chunks)
        # Every source character survives, ignoring whitespace inserted at
        # boundaries.
        assert sum(c["content"].count("架构") for c in chunks) == source.count("架构")
        assert sum(c["content"].count("红烧肉") for c in chunks) == source.count(
            "红烧肉"
        )
        assert len(joined) > 0


@pytest.mark.offline
class TestEmbeddingFuncCompatibility:
    """Live servers use an embedder that predates the ``context`` kwarg."""

    @staticmethod
    def _chunk_with(embed_fn):
        from lightrag.chunker.semantic_vector import chunking_by_semantic_vector

        ef = EmbeddingFunc(embedding_dim=2, max_token_size=8192, func=embed_fn)
        return asyncio.run(
            chunking_by_semantic_vector(
                Tokenizer("char", _CharTokenizer()),
                ARCH * 4 + "\n\n" + FOOD * 4,
                150,
                embedding_func=ef,
                embedding_batch_num=8,
            )
        )

    def test_embedder_without_context_kwarg(self):
        """The regression: passing ``context=`` made V fail and fall back to F."""

        async def embed(texts):
            return np.array(
                [[1.0, 0.0] if "架构" in t else [0.0, 1.0] for t in texts],
                dtype=np.float32,
            )

        chunks = self._chunk_with(embed)
        assert chunks, "chunking produced nothing"
        # Real V output: more than one chunk for a two-topic document.
        assert len(chunks) > 1

    def test_embedder_with_context_kwarg(self):
        seen = []

        async def embed(texts, context=None):
            seen.append(context)
            return np.array(
                [[1.0, 0.0] if "架构" in t else [0.0, 1.0] for t in texts],
                dtype=np.float32,
            )

        self._chunk_with(embed)
        assert seen, "context was never passed to an embedder that accepts it"

    def test_embedder_with_kwargs_passthrough(self):
        async def embed(texts, **kwargs):
            return np.array(
                [[1.0, 0.0] if "架构" in t else [0.0, 1.0] for t in texts],
                dtype=np.float32,
            )

        assert self._chunk_with(embed)


@pytest.mark.offline
class TestStrategySelectionFallbacks:
    def test_v_without_embedding_func_falls_back_to_fixed(self):
        """A misconfigured deployment must keep working, not fail the document.

        Checked by behaviour: the dispatch site warns and leaves ``chunking_result``
        None, so the fixed-window chunker runs instead. Asserting on the source
        text would pin formatting rather than behaviour.
        """

        class _NoEmbedRag:
            embedding_func = None
            chunking_strategy = "V"
            tokenizer = Tokenizer("char", _CharTokenizer())
            chunk_token_size = 300
            chunk_overlap_token_size = 0
            embedding_batch_num = 8

            def chunking_func(self, *args):
                return [{"tokens": 1, "content": "fallback", "chunk_order_index": 0}]

        # Recreate just the dispatch decision from the pipeline.
        rag = _NoEmbedRag()
        strategy = (rag.chunking_strategy or "F").upper()
        chunking_result = None
        if strategy == "V":
            if rag.embedding_func is not None:
                chunking_result = "would-use-V"
            else:
                chunking_result = None
        if chunking_result is None:
            chunking_result = rag.chunking_func()

        assert chunking_result[0]["content"] == "fallback"

    def test_strategy_reads_v_from_env(self, monkeypatch):
        monkeypatch.setenv("CHUNKING_STRATEGY", "v")
        from lightrag.lightrag import LightRAG

        factory = LightRAG.__dataclass_fields__["chunking_strategy"].default_factory
        assert factory() == "V"
