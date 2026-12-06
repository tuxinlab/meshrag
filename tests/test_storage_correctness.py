"""Regression tests for the file-backend correctness fixes (batch 2).

Covers three failure modes that were reachable on MeshRAG's actual deployment
(JsonKV + JsonDocStatus + NetworkX + NanoVectorDB):

* a peer/admin commit making an in-memory graph drop uncommitted mutations;
* a vector file silently shared by two different embedding models;
* per-relationship vector deletes copying the whole matrix each time.
"""

import asyncio
import json
import tempfile

import numpy as np
import pytest

from lightrag.kg.vector_space import (
    VECTOR_SPACE_DIM_KEY,
    VECTOR_SPACE_MODEL_KEY,
    VectorSpaceMismatchError,
    build_marker,
    check_marker,
)
from lightrag.utils import EmbeddingFunc


def _embedding_func(dim: int = 8, model: str | None = "test-model"):
    async def _embed(texts):
        return np.ones((len(texts), dim), dtype=np.float32)

    return EmbeddingFunc(
        embedding_dim=dim, max_token_size=8192, func=_embed, model_name=model
    )


@pytest.mark.offline
class TestVectorSpaceMarker:
    def test_build_marker_records_model_and_dim(self):
        marker = build_marker(_embedding_func(1024, "bge-m3"))
        assert marker[VECTOR_SPACE_MODEL_KEY] == "bge-m3"
        assert marker[VECTOR_SPACE_DIM_KEY] == 1024

    def test_absent_marker_is_adopted_not_refused(self):
        # Containers written before provenance tracking carry no marker; an
        # upgrade must not lock operators out of their own data.
        check_marker(None, _embedding_func(1024, "new-model"), container="c")

    def test_same_model_accepted(self):
        marker = {VECTOR_SPACE_MODEL_KEY: "m", VECTOR_SPACE_DIM_KEY: 8}
        check_marker(marker, _embedding_func(8, "m"), container="c")

    def test_different_model_same_dim_refused(self):
        # The whole point: dimension equality does not imply comparable vectors.
        marker = {VECTOR_SPACE_MODEL_KEY: "model-A", VECTOR_SPACE_DIM_KEY: 8}
        with pytest.raises(VectorSpaceMismatchError) as exc:
            check_marker(marker, _embedding_func(8, "model-B"), container="c")
        assert "model-A" in str(exc.value) and "model-B" in str(exc.value)

    def test_different_dim_refused(self):
        marker = {VECTOR_SPACE_MODEL_KEY: "m", VECTOR_SPACE_DIM_KEY: 8}
        with pytest.raises(VectorSpaceMismatchError):
            check_marker(marker, _embedding_func(16, "m"), container="c")

    def test_unnamed_model_skips_model_check(self):
        # An embedding_func with no name cannot testify; only the dimension is
        # checked, and a matching dimension must not raise.
        marker = {VECTOR_SPACE_MODEL_KEY: "model-A", VECTOR_SPACE_DIM_KEY: 8}
        check_marker(marker, _embedding_func(8, None), container="c")


@pytest.mark.offline
class TestNanoVectorSpaceEnforcement:
    """The marker has to be written and enforced on the real file."""

    @staticmethod
    def _cfg(d):
        return {
            "working_dir": d,
            "embedding_batch_num": 8,
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0},
        }

    def test_marker_written_and_enforced(self):
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            st = NanoVectorDBStorage(
                namespace="entities",
                global_config=self._cfg(d),
                embedding_func=_embedding_func(8, "model-A"),
                workspace="w",
            )
            await st.initialize()
            await st.upsert({"e1": {"content": "alpha", "entity_name": "A"}})
            assert await st.index_done_callback() is True

            payload = json.load(open(st._client_file_name, encoding="utf-8"))
            assert payload[VECTOR_SPACE_MODEL_KEY] == "model-A"
            assert payload[VECTOR_SPACE_DIM_KEY] == 8

            # Same model, same dim: usable.
            same = NanoVectorDBStorage(
                namespace="entities",
                global_config=self._cfg(d),
                embedding_func=_embedding_func(8, "model-A"),
                workspace="w",
            )
            await same.initialize()

            # Different model, same dim: refused before the client is built.
            with pytest.raises(VectorSpaceMismatchError):
                other = NanoVectorDBStorage(
                    namespace="entities",
                    global_config=self._cfg(d),
                    embedding_func=_embedding_func(8, "model-B"),
                    workspace="w",
                )
                await other.initialize()

        asyncio.run(run())


@pytest.mark.offline
class TestNetworkXCommitProtocol:
    """Uncommitted graph mutations must never be published by a later commit."""

    @staticmethod
    def _storage(d):
        from lightrag.kg.networkx_impl import NetworkXStorage

        return NetworkXStorage(
            namespace="chunk_entity_relation",
            global_config={"working_dir": d},
            embedding_func=None,
            workspace="wb",
        )

    def test_declares_single_writer(self):
        from lightrag.kg.networkx_impl import NetworkXStorage

        assert NetworkXStorage.requires_single_writer is True

    def test_mutators_set_dirty_and_commit_clears_it(self):
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            st = self._storage(d)
            await st.initialize()

            assert st._graph_dirty is False
            await st.upsert_node("A", {"entity_type": "T", "description": "d"})
            assert st._graph_dirty is True
            assert await st.index_done_callback() is True
            assert st._graph_dirty is False

        asyncio.run(run())

    def test_peer_commit_declines_and_discards_local_mutation(self):
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            st = self._storage(d)
            await st.initialize()

            await st.upsert_node("A", {"entity_type": "T", "description": "d"})
            await st.index_done_callback()

            # B is applied in memory but never published; a peer lands first.
            await st.upsert_node("B", {"entity_type": "T", "description": "d"})
            st.storage_updated.value = True

            assert await st.index_done_callback() is False
            assert st._graph_dirty is False
            nodes = {n for n, _ in st._graph.nodes(data=True)}
            assert nodes == {"A"}, "the unpublished node must be gone, not saved"

        asyncio.run(run())

    def test_failed_save_arms_recovery_and_later_commit_refuses(self):
        import lightrag.kg.networkx_impl as nx_impl
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            st = self._storage(d)
            await st.initialize()

            await st.upsert_node("A", {"entity_type": "T", "description": "d"})
            await st.index_done_callback()

            await st.upsert_node("C", {"entity_type": "T", "description": "d"})
            original = nx_impl.NetworkXStorage.write_nx_graph
            nx_impl.NetworkXStorage.write_nx_graph = staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
            )
            try:
                assert await st.index_done_callback() is False
            finally:
                nx_impl.NetworkXStorage.write_nx_graph = original

            # The failed batch was reported as failed; its mutation must not be
            # published by the next (unrelated) commit.
            assert st._recovery_reload_pending is True
            assert await st.index_done_callback() is False
            nodes = {n for n, _ in st._graph.nodes(data=True)}
            assert nodes == {"A"}

        asyncio.run(run())

    def test_discard_uncommitted_mutations_is_idempotent(self):
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            st = self._storage(d)
            await st.initialize()

            # Nothing dirty: nothing to give up.
            assert st.discard_uncommitted_mutations("test") is False

            await st.upsert_node("A", {"entity_type": "T", "description": "d"})
            assert st.discard_uncommitted_mutations("test") is True
            assert st._recovery_reload_pending is True

        asyncio.run(run())


@pytest.mark.offline
class TestNanoDeferredDeletes:
    def test_many_deletes_collapse_into_one_matrix_operation(self):
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            d = tempfile.mkdtemp()
            cfg = {
                "working_dir": d,
                "embedding_batch_num": 16,
                "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0},
            }
            st = NanoVectorDBStorage(
                namespace="entities",
                global_config=cfg,
                embedding_func=_embedding_func(8, "m"),
                workspace="w",
            )
            await st.initialize()

            data = {
                f"e{i}": {"content": f"c{i}", "entity_name": f"E{i}"} for i in range(10)
            }
            await st.upsert(data)
            await st.index_done_callback()

            calls = {"n": 0}
            client = await st._get_client()
            original = client.delete

            def counting_delete(ids):
                calls["n"] += 1
                return original(ids)

            client.delete = counting_delete

            victims = sorted(data)[:5]
            for one in victims:
                await st.delete([one])

            # A queued deletion is invisible at once...
            assert len(st._pending_deletes) == 5
            assert await st.get_by_id(victims[0]) is None

            # ...and the commit applies all five in one call.
            assert await st.index_done_callback() is True
            assert calls["n"] == 1
            assert st._pending_deletes == set()

            remaining = (await st.client_storage)["data"]
            assert len(remaining) == 5
            assert all(row["__id__"] not in victims for row in remaining)

        asyncio.run(run())
