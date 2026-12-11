"""Regression tests for the query-failure and namespace-lifecycle fixes.

Two properties are pinned here:

* A failing vector search must raise, not degrade into "no results" — the two
  are indistinguishable to the caller otherwise.
* A namespace released by the last instance holding it must be torn down, and
  releasing must not lose data that only lived in memory.
"""

import asyncio

import pytest


@pytest.mark.offline
class TestVectorContextDoesNotSwallow:
    """A vector-store failure must surface instead of looking like an empty corpus."""

    class _FailingVdb:
        cosine_better_than_threshold = 0.2

        async def query(self, *args, **kwargs):
            raise RuntimeError("milvus unreachable")

    class _Param:
        chunk_top_k = 5
        top_k = 5

    def test_query_error_propagates(self):
        from lightrag import operate

        with pytest.raises(RuntimeError, match="milvus unreachable"):
            asyncio.run(
                operate._get_vector_context(
                    "q", self._FailingVdb(), self._Param(), None
                )
            )

    def test_genuinely_empty_result_still_returns_list(self):
        class _EmptyVdb:
            cosine_better_than_threshold = 0.2

            async def query(self, *args, **kwargs):
                return []

        from lightrag import operate

        result = asyncio.run(
            operate._get_vector_context("q", _EmptyVdb(), self._Param(), None)
        )
        assert result == []

    def test_source_has_no_catch_all(self):
        # Guards against a future refactor reintroducing the swallow.
        import inspect

        from lightrag import operate

        source = inspect.getsource(operate._get_vector_context)
        assert "Error in _get_vector_context" not in source


@pytest.mark.offline
class TestNamespaceLifecycle:
    @staticmethod
    def _fresh_shared_data():
        """Re-initialize the shared-data module so counts start from zero."""
        import lightrag.kg.shared_storage as ss

        ss.finalize_share_data()
        ss.initialize_share_data()
        return ss

    def test_holders_count_and_release_at_zero(self):
        ss = self._fresh_shared_data()

        async def run():
            await ss.get_namespace_data("full_docs", workspace="kbA")
            assert await ss.try_initialize_namespace("full_docs", workspace="kbA")
            assert not await ss.try_initialize_namespace("full_docs", workspace="kbA")
            ns = "kbA:full_docs"
            assert ss._init_holders[ns] == 2
            ss._shared_dicts[ns]["row"] = 1

            # First release: the other holder is still alive, so data stays.
            assert await ss.leave_namespace_init("full_docs", workspace="kbA") is False
            assert dict(ss._shared_dicts[ns]) == {"row": 1}

            # Last release: flag and contents both go.
            assert await ss.leave_namespace_init("full_docs", workspace="kbA") is True
            assert ns not in ss._init_flags
            assert ns not in ss._init_holders
            assert dict(ss._shared_dicts[ns]) == {}

        asyncio.run(run())

    def test_release_without_hold_is_a_noop(self):
        ss = self._fresh_shared_data()

        async def run():
            # No matching try_initialize_namespace: must not raise or corrupt.
            assert await ss.leave_namespace_init("never_held", workspace="kbZ") is False

        asyncio.run(run())

    def test_many_knowledge_bases_leave_nothing_behind(self):
        # The leak this fixes: 20 KBs x 6 namespaces used to stay resident.
        ss = self._fresh_shared_data()
        namespaces = (
            "full_docs",
            "text_chunks",
            "doc_status",
            "entities",
            "relationships",
            "chunks",
        )

        async def run():
            for kb in range(20):
                for ns in namespaces:
                    ws = f"leak{kb}"
                    await ss.get_namespace_data(ns, workspace=ws)
                    await ss.try_initialize_namespace(ns, workspace=ws)
                    await ss.leave_namespace_init(ns, workspace=ws)

            prefix = "leak"
            assert not [k for k in ss._init_flags if k.startswith(prefix)]
            assert not [k for k in ss._init_holders if k.startswith(prefix)]
            assert not [
                k for k, v in ss._shared_dicts.items() if k.startswith(prefix) and v
            ]

        asyncio.run(run())

    def test_released_namespace_reloads_from_disk(self):
        # Releasing must not lose records that were only in memory: finalize
        # flushes before it releases, so a second instance sees them.
        import tempfile

        from lightrag.kg.json_kv_impl import JsonKVStorage

        d = tempfile.mkdtemp()
        cfg = {"working_dir": d, "embedding_batch_num": 4}

        async def run():
            first = JsonKVStorage(
                namespace="full_docs",
                global_config=cfg,
                embedding_func=None,
                workspace="reload",
            )
            await first.initialize()
            await first.upsert({"doc-1": {"content": "hello"}})
            # Deliberately no explicit index_done_callback: finalize must flush.
            await first.finalize()

            second = JsonKVStorage(
                namespace="full_docs",
                global_config=cfg,
                embedding_func=None,
                workspace="reload",
            )
            await second.initialize()
            row = await second.get_by_id("doc-1")
            assert row is not None and row["content"] == "hello"
            await second.finalize()

        asyncio.run(run())
