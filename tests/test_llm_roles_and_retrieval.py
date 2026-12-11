"""Regression tests for role-based LLM config and the retrieval fixes.

Three properties are pinned:

* the four LLM roles exist with independent queues and a conservative default
  concurrency (four roles per instance must not multiply the base limit);
* a query that fails validation does so for the right reason (blank vs. too
  short), with CJK weighted properly and ``bypass`` exempt from the minimum;
* a keyword list that the model left empty still queries the right store.
"""

import asyncio

import pytest


@pytest.mark.offline
class TestRoleLLMConfig:
    @staticmethod
    def _rag(**kwargs):
        import tempfile

        import numpy as np

        from lightrag.lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        async def llm(prompt, system_prompt=None, **kw):
            return "ok"

        async def emb(texts):
            return np.ones((len(texts), 8), dtype=np.float32)

        return LightRAG(
            working_dir=tempfile.mkdtemp(),
            workspace="roles",
            llm_model_func=llm,
            llm_model_name="m",
            embedding_func=EmbeddingFunc(
                embedding_dim=8, max_token_size=8192, func=emb
            ),
            vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.2},
            **kwargs,
        )

    def test_all_four_roles_have_queues(self):
        from lightrag.llm_roles import ROLES

        rag = self._rag()
        assert set(rag._role_llm_states) == {spec.name for spec in ROLES}
        for state in rag._role_llm_states.values():
            assert state.wrapped is not None

    def test_default_max_async_is_one_per_role(self):
        # Four roles per instance times up to 50 cached KBs: inheriting the base
        # limit would multiply effective concurrency fourfold.
        rag = self._rag(llm_model_max_async=8)
        for name, state in rag._role_llm_states.items():
            assert state.max_async == 1, f"{name} inherited the base limit"

    def test_explicit_role_config_wins(self):
        from lightrag.llm_roles import RoleLLMConfig

        async def cheap_llm(prompt, system_prompt=None, **kw):
            return "cheap"

        rag = self._rag(
            role_llm_configs={
                "extract": RoleLLMConfig(func=cheap_llm, max_async=3, timeout=60)
            }
        )
        state = rag._role_llm_states["extract"]
        assert state.max_async == 3
        assert state.timeout == 60
        assert state.raw_func is cheap_llm
        # An unconfigured role keeps the conservative default.
        assert rag._role_llm_states["query"].max_async == 1

    def test_unknown_role_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown role_llm_configs"):
            self._rag(role_llm_configs={"nonsense": {"max_async": 1}})

    def test_role_queue_actually_runs(self):
        rag = self._rag()
        out = asyncio.run(rag._role_llm_states["query"].wrapped("hello"))
        assert out == "ok"


@pytest.mark.offline
class TestQueryValidation:
    @staticmethod
    def _validate(query, mode="mix"):
        from lightrag.api.routers.query_routes import QueryRequest

        return QueryRequest(query=query, mode=mode)

    @pytest.mark.parametrize("query", ["", "   ", "\t\n "])
    def test_blank_query_rejected(self, query):
        with pytest.raises(Exception):
            self._validate(query)

    def test_two_character_cjk_query_accepted(self):
        # A bare len() check treated this as too short even though it is a
        # complete Chinese word.
        self._validate("红烧")

    def test_single_latin_character_rejected(self):
        with pytest.raises(Exception):
            self._validate("a")

    def test_normal_query_accepted(self):
        self._validate("what is graph rag")

    def test_bypass_exempt_from_minimum_but_not_from_blank(self):
        self._validate("x", mode="bypass")
        with pytest.raises(Exception):
            self._validate("  ", mode="bypass")


@pytest.mark.offline
class TestKgKeywordFallback:
    """An empty keyword list must not change which store a mode queries."""

    @staticmethod
    def _resolve(mode, ll, hl):
        from lightrag.operate import _resolve_kg_search_queries

        return _resolve_kg_search_queries(mode, ll, hl)

    def test_local_without_low_level_stays_local(self):
        # Regression: this used to fall into the hybrid branch and run a
        # relationship search, i.e. a silent global query.
        entity_q, relation_q = self._resolve("local", "", "Alpha Beta")
        assert entity_q == "Alpha Beta"
        assert relation_q == ""

    def test_global_without_high_level_stays_global(self):
        entity_q, relation_q = self._resolve("global", "Alpha", "")
        assert entity_q == ""
        assert relation_q == "Alpha"

    def test_hybrid_without_low_level_still_queries_entities(self):
        # Regression: the entity store went unqueried in this case.
        entity_q, relation_q = self._resolve("hybrid", "", "Alpha")
        assert entity_q == "Alpha"
        assert relation_q == "Alpha"

    def test_normal_lists_are_untouched(self):
        entity_q, relation_q = self._resolve("mix", "low", "high")
        assert (entity_q, relation_q) == ("low", "high")

    def test_no_fallback_when_both_empty(self):
        assert self._resolve("mix", "", "") == ("", "")


@pytest.mark.offline
class TestRerankRetryClassification:
    @staticmethod
    def _transient(exc):
        from lightrag.rerank import _is_transient_rerank_error

        return _is_transient_rerank_error(exc)

    def test_transient_errors_are_retried(self):
        import aiohttp

        assert self._transient(asyncio.TimeoutError())
        assert self._transient(aiohttp.ClientConnectionError("refused"))
        assert self._transient(
            aiohttp.ClientResponseError(request_info=None, history=(), status=500)
        )
        assert self._transient(
            aiohttp.ClientResponseError(request_info=None, history=(), status=429)
        )

    def test_permanent_errors_are_not_retried(self):
        import aiohttp

        # Retrying a 401 or a malformed 400 can never succeed and only adds
        # latency before the first streamed token.
        for status in (400, 401, 403, 404, 422):
            assert not self._transient(
                aiohttp.ClientResponseError(
                    request_info=None, history=(), status=status
                )
            ), f"status {status} must not be retried"

    def test_rejects_invalid_chunk_bounds(self):
        from lightrag.rerank import chunk_documents_for_rerank

        with pytest.raises(ValueError, match="max_tokens"):
            chunk_documents_for_rerank(["x"], max_tokens=0)
        with pytest.raises(ValueError, match="overlap_tokens"):
            chunk_documents_for_rerank(["x"], overlap_tokens=-1)

    def test_short_document_passes_through(self):
        from lightrag.rerank import chunk_documents_for_rerank

        docs, indices = chunk_documents_for_rerank(["a short doc"], max_tokens=512)
        assert docs == ["a short doc"]
        assert indices == [0]
