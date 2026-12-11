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
    async def _embed(texts, **_):
        # Query-time calls pass a scheduling priority; ignore it.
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

    def test_upsert_supersedes_a_queued_delete(self):
        """Ingestion rewrites a relationship as delete-then-upsert of one id.

        The commit used to apply the queued delete on top of the row the
        upsert had just written, so with NanoVectorDB every relationship
        vector was erased at the end of a batch: a knowledge base with 114
        edges came out of ingestion with 5 of them, the manually created ones.
        """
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
                namespace="relationships",
                global_config=cfg,
                embedding_func=_embedding_func(8, "m"),
                workspace="w",
            )
            # LightRAG sets this on its vector storages; a bare one keeps no
            # metadata column at all.
            st.meta_fields = {"content"}
            await st.initialize()
            data = {f"r{i}": {"content": f"c{i}"} for i in range(3)}
            await st.upsert(data)
            await st.index_done_callback()

            # What _merge_edges_then_upsert does for every relationship,
            # whether the edge is new or already in the graph.
            await st.delete(["r1"])
            await st.upsert({"r1": {"content": "rewritten"}})
            assert (await st.get_by_id("r1"))["content"] == "rewritten"

            assert await st.index_done_callback() is True
            assert st._pending_deletes == set()
            assert (await st.get_by_id("r1"))["content"] == "rewritten"
            # ...and retrieval finds the rewritten row next to the others.
            hits = await st.query("anything", top_k=10)
            assert sorted(h["id"] for h in hits) == ["r0", "r1", "r2"], hits

            # And it is the rewritten row that reached the file.
            reloaded = NanoVectorDBStorage(
                namespace="relationships",
                global_config=cfg,
                embedding_func=_embedding_func(8, "m"),
                workspace="w",
            )
            reloaded.meta_fields = {"content"}
            await reloaded.initialize()
            assert (await reloaded.get_by_id("r1"))["content"] == "rewritten"

            # A delete that is not followed by an upsert still lands.
            await reloaded.delete(["r1"])
            assert await reloaded.index_done_callback() is True
            assert (await reloaded.get_by_id("r1")) is None

        asyncio.run(run())

    def test_relationships_keep_their_vectors_through_ingestion(self, tmp_path):
        """The ingestion path end to end: new edge, then the same edge merged.

        Drives ``_merge_edges_then_upsert`` exactly as the pipeline does and
        commits, then reads the vector store back the way retrieval does.
        """
        from lightrag import operate
        from lightrag.kg.shared_storage import initialize_share_data
        from lightrag.utils import compute_mdhash_id

        initialize_share_data()

        async def run():
            rag = TestAdminWriteGateWaitsForPipeline._rag(
                tmp_path, workspace="rel-vectors"
            )
            await rag.initialize_storages()
            try:
                graph, ent_vdb, rel_vdb = (
                    rag.chunk_entity_relation_graph,
                    rag.entities_vdb,
                    rag.relationships_vdb,
                )
                for name in ("甲", "乙", "丙"):
                    await graph.upsert_node(
                        name,
                        node_data={
                            "entity_id": name,
                            "entity_type": "概念",
                            "description": f"实体{name}",
                            "source_id": "chunk-1",
                            "file_path": "f.txt",
                        },
                    )

                async def write_edge(src, tgt, description):
                    await operate._merge_edges_then_upsert(
                        src,
                        tgt,
                        [
                            {
                                "description": description,
                                "keywords": "相关",
                                "weight": 1.0,
                                "source_id": "chunk-1",
                                "file_path": "f.txt",
                            }
                        ],
                        graph,
                        rel_vdb,
                        ent_vdb,
                        rag._build_global_config(),
                    )

                await write_edge("甲", "乙", "甲与乙相关")
                await write_edge("甲", "丙", "甲与丙相关")
                # The second document merges into an edge that already exists.
                await write_edge("甲", "乙", "甲与乙再次相关")
                assert len(await graph.get_all_edges()) == 2
                await rag._insert_done()

                # The stored row keeps the relation's content (keywords,
                # endpoints and description), which is what it is found by.
                for src, tgt, text in (
                    ("甲", "乙", "再次相关"),
                    ("甲", "丙", "甲与丙相关"),
                ):
                    a, b = sorted((src, tgt))
                    rel_id = compute_mdhash_id(a + b, prefix="rel-")
                    row = await rel_vdb.get_by_id(rel_id)
                    assert row is not None, f"{src}~{tgt} lost its vector"
                    assert text in row["content"], row
                hits = await rel_vdb.query("相关", top_k=10)
                assert len(hits) == 2, [h["id"] for h in hits]
            finally:
                await rag.finalize_storages()

            # Reopen from the files: what retrieval will see after a restart.
            on_disk = json.loads(
                (tmp_path / "rag" / "rel-vectors" / "vdb_relationships.json").read_text(
                    encoding="utf-8"
                )
            )
            assert len(on_disk["data"]) == 2, on_disk["data"]

        asyncio.run(run())


@pytest.mark.offline
class TestAdminWriteGateWaitsForPipeline:
    """The admin gate must actually serialise against ingestion.

    The gate used to take only ``graph_admin_write``, a lock no ingestion path
    ever acquires, so an admin commit could still land between a pipeline
    batch's merge and its commit — exactly the interleaving the gate documents
    as its reason to exist. These tests pin the second half: the gate waits for
    ``pipeline_status["busy"]`` to clear, and gives up with a retryable error
    instead of blocking a request forever.
    """

    @staticmethod
    def _rag(tmp_path, workspace="gate"):
        from lightrag.lightrag import LightRAG
        from lightrag.utils import Tokenizer

        class _Tok:
            def encode(self, content):
                return [ord(c) for c in content]

            def decode(self, tokens):
                return "".join(chr(t) for t in tokens)

        async def _llm(*args, **kwargs):
            return "ok"

        return LightRAG(
            working_dir=str(tmp_path / "rag"),
            # pipeline_status lives in process-wide shared storage keyed by
            # workspace, so each test needs its own or it inherits the previous
            # test's busy flag.
            workspace=workspace,
            llm_model_func=_llm,
            embedding_func=_embedding_func(8, "gate-model"),
            tokenizer=Tokenizer("t", _Tok()),
            max_parallel_insert=1,
        )

    def test_gate_waits_until_pipeline_goes_idle(self, tmp_path, monkeypatch):
        from lightrag.kg.shared_storage import (
            get_namespace_data,
            get_namespace_lock,
            initialize_pipeline_status,
            initialize_share_data,
        )

        initialize_share_data()

        async def run():
            rag = self._rag(tmp_path, workspace="gate-waits")
            await rag.initialize_storages()
            try:
                await initialize_pipeline_status(workspace=rag.workspace)
                status = await get_namespace_data(
                    "pipeline_status", workspace=rag.workspace
                )
                lock = get_namespace_lock("pipeline_status", workspace=rag.workspace)
                async with lock:
                    status["busy"] = True

                # Release the pipeline shortly after the gate starts waiting.
                async def release():
                    await asyncio.sleep(0.3)
                    async with lock:
                        status["busy"] = False

                releaser = asyncio.create_task(release())
                entered_at = asyncio.get_running_loop().time()
                async with rag._admin_write_gate("test_op"):
                    elapsed = asyncio.get_running_loop().time() - entered_at
                await releaser

                # It cannot have entered the body while the pipeline was busy.
                assert elapsed >= 0.25, f"gate did not wait (elapsed={elapsed:.2f}s)"
            finally:
                await rag.finalize_storages()

        asyncio.run(run())

    def test_gate_raises_retryable_error_when_pipeline_stays_busy(
        self, tmp_path, monkeypatch
    ):
        from lightrag.exceptions import GraphWriteBusyError
        from lightrag.kg.shared_storage import (
            get_namespace_data,
            get_namespace_lock,
            initialize_pipeline_status,
            initialize_share_data,
        )

        initialize_share_data()
        # A tiny budget keeps the test fast; the gate reads it at call time.
        monkeypatch.setenv("GRAPH_ADMIN_WAIT_SECONDS", "0.3")

        async def run():
            rag = self._rag(tmp_path, workspace="gate-busy")
            await rag.initialize_storages()
            try:
                await initialize_pipeline_status(workspace=rag.workspace)
                status = await get_namespace_data(
                    "pipeline_status", workspace=rag.workspace
                )
                lock = get_namespace_lock("pipeline_status", workspace=rag.workspace)
                async with lock:
                    status["busy"] = True

                with pytest.raises(GraphWriteBusyError) as exc:
                    async with rag._admin_write_gate("test_op"):
                        pytest.fail("gate body must not run while the pipeline is busy")

                # The message has to say what to do, since the UI surfaces it.
                assert "retry" in str(exc.value).lower()
            finally:
                await rag.finalize_storages()

        asyncio.run(run())

    def test_gate_does_not_wait_when_pipeline_was_never_initialised(self, tmp_path):
        """No pipeline_status means no pipeline can be running, so no wait.

        Embedded callers and tests drive the graph without ever starting the
        ingestion pipeline. Letting PipelineNotInitializedError escape the gate
        (or waiting the full budget for a pipeline that cannot exist) would
        break every admin write in that setup.
        """
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            rag = self._rag(tmp_path, workspace="gate-fresh")
            # Constructing LightRAG builds the NetworkX storage, so the gate
            # applies; pipeline_status stays uninitialised on purpose.
            assert rag._admin_write_gate_required() is True

            entered_at = asyncio.get_running_loop().time()
            async with rag._admin_write_gate("test_op"):
                pass
            elapsed = asyncio.get_running_loop().time() - entered_at
            assert elapsed < 1.0, f"gate waited without a pipeline ({elapsed:.2f}s)"

        asyncio.run(run())


@pytest.mark.offline
class TestSelfLoopRelation:
    """A relation whose two endpoints are the same entity must be refused.

    ``acreate_relation`` takes the relation key lock on ``[source, target]``.
    With both equal that asked for one non-reentrant lock twice, so the request
    never returned -- and it kept the admin write gate, so every later graph
    write and the ingestion pipeline of that knowledge base hung until restart.
    One bad HTTP request was enough to wedge the whole knowledge base.
    """

    def test_duplicate_keys_do_not_deadlock_the_keyed_lock(self):
        from lightrag.kg.shared_storage import (
            get_storage_keyed_lock,
            initialize_share_data,
        )

        initialize_share_data()

        async def run():
            for keys in (["a", "a"], ["b", "a", "b", "a"], ["c"], ["d", "d"]):
                async with get_storage_keyed_lock(keys, namespace="selfloop-test"):
                    pass

        asyncio.run(asyncio.wait_for(run(), timeout=5))

    def test_self_relation_is_refused_and_the_graph_stays_writable(self, tmp_path):
        from lightrag.kg.shared_storage import initialize_share_data

        initialize_share_data()

        async def run():
            rag = TestAdminWriteGateWaitsForPipeline._rag(
                tmp_path, workspace="selfloop-refused"
            )
            await rag.initialize_storages()
            try:
                await rag.acreate_entity(
                    "甲", {"description": "实体甲", "entity_type": "概念"}
                )

                with pytest.raises(ValueError) as exc:
                    await asyncio.wait_for(
                        rag.acreate_relation(
                            "甲", "甲", {"description": "自己指向自己"}
                        ),
                        timeout=5,
                    )
                assert "self-loop" in str(exc.value)

                # Nothing is left behind: the refusal wrote no edge and no
                # vector, and the next write still gets through.
                assert not await rag.chunk_entity_relation_graph.has_edge("甲", "甲")
                from lightrag.utils import compute_mdhash_id

                assert not await rag.relationships_vdb.get_by_id(
                    compute_mdhash_id("甲甲", prefix="rel-")
                )
                await asyncio.wait_for(
                    rag.acreate_entity(
                        "乙", {"description": "实体乙", "entity_type": "概念"}
                    ),
                    timeout=5,
                )
                await asyncio.wait_for(
                    rag.acreate_relation(
                        "甲", "乙", {"description": "甲与乙相关", "keywords": "相关"}
                    ),
                    timeout=5,
                )
                assert await rag.chunk_entity_relation_graph.has_edge("甲", "乙")
            finally:
                await rag.finalize_storages()

        asyncio.run(run())
