"""Regression tests for the paths where a write does not land.

These cover the file-backend storages MeshRAG is deployed with (JsonKV +
JsonDocStatus + NetworkX + NanoVectorDB) in the situations an operator only
meets in production: a commit that is declined or fails, a storage file that
cannot be read for a moment, an instance that is finalized twice. In each of
them the system used to report success and quietly drop data.
"""

import asyncio
import json
from types import MethodType
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest

from lightrag.base import DocStatus
from lightrag.lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


def _embedding_func(dim: int = 8, model: str | None = "test-model") -> EmbeddingFunc:
    async def _embed(texts):
        return np.ones((len(texts), dim), dtype=np.float32)

    return EmbeddingFunc(
        embedding_dim=dim, max_token_size=8192, func=_embed, model_name=model
    )


async def _dummy_llm(*args, **kwargs) -> str:
    return "ok"


def _chunking_func(
    tokenizer,
    content,
    split_by_character,
    split_by_character_only,
    chunk_overlap_token_size,
    chunk_token_size,
) -> list[dict]:
    return [{"tokens": 1, "content": content, "chunk_order_index": 0}]


def _rag(tmp_path, workspace: str, chunking: bool = False) -> LightRAG:
    return LightRAG(
        working_dir=str(tmp_path / "rag"),
        workspace=f"{workspace}_{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=_embedding_func(8, "test-model"),
        tokenizer=Tokenizer("t", _SimpleTokenizerImpl()),
        chunking_func=_chunking_func if chunking else None,
        max_parallel_insert=1,
    )


def _doc_row(**extra) -> dict:
    row = {
        "status": DocStatus.PENDING,
        "content_summary": "summary",
        "content_length": 7,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "file_path": "b.txt",
        "track_id": "track-1",
    }
    row.update(extra)
    return row


async def _no_entities(self, chunks, pipeline_status=None, pipeline_status_lock=None):
    return []


# -------------------------------------------------------------- commit reporting
@pytest.mark.asyncio
async def test_insert_done_raises_when_a_storage_declines_the_commit(
    tmp_path, monkeypatch
):
    """A commit that returned False published nothing, so it is not a success.

    ``NetworkXStorage.index_done_callback`` documents that it returns False
    when the in-memory mutations did not reach the file. ``_insert_done`` used
    to gather the results and drop them.
    """
    from lightrag.exceptions import IndexFlushError

    rag = _rag(tmp_path, "declined")
    await rag.initialize_storages()
    try:
        storage = rag.full_docs
        real = storage.index_done_callback

        async def decline():
            await real()
            return False

        monkeypatch.setattr(storage, "index_done_callback", decline)
        with pytest.raises(IndexFlushError) as exc:
            await rag._insert_done()
        assert "JsonKVStorage" in str(exc.value)
        assert "declined" in str(exc.value)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_insert_done_raises_when_a_storage_commit_raises(tmp_path, monkeypatch):
    from lightrag.exceptions import IndexFlushError

    rag = _rag(tmp_path, "raised")
    await rag.initialize_storages()
    try:
        monkeypatch.setattr(
            rag.text_chunks,
            "index_done_callback",
            AsyncMock(side_effect=OSError(28, "No space left on device")),
        )
        with pytest.raises(IndexFlushError) as exc:
            await rag._insert_done()
        assert isinstance(exc.value.__cause__, OSError)
        assert "text_chunks" in str(exc.value) or "JsonKVStorage" in str(exc.value)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_insert_done_is_silent_when_every_storage_commits(tmp_path):
    rag = _rag(tmp_path, "committed")
    await rag.initialize_storages()
    try:
        await rag._insert_done()
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_ok", [True, False])
async def test_document_is_only_processed_when_its_commit_landed(
    tmp_path, monkeypatch, commit_ok
):
    """PROCESSED means the document's graph is on disk, not merely in memory.

    The status used to be written before the commit and left standing when the
    commit was declined, so the document reported success with none of its
    entities recoverable.
    """
    from lightrag.kg.shared_storage import initialize_pipeline_status

    rag = _rag(tmp_path, "pipeline-commit", chunking=True)
    await rag.initialize_storages()
    try:
        await initialize_pipeline_status(workspace=rag.workspace)
        rag._process_extract_entities = MethodType(_no_entities, rag)
        await rag.apipeline_enqueue_documents(
            input="some text for the pipeline", file_paths="a.txt"
        )
        monkeypatch.setattr(
            rag.chunk_entity_relation_graph,
            "index_done_callback",
            AsyncMock(return_value=commit_ok),
        )

        await rag.apipeline_process_enqueue_documents()

        docs = await rag.doc_status.get_docs_by_status(
            DocStatus.PROCESSED if commit_ok else DocStatus.FAILED
        )
        other = await rag.doc_status.get_docs_by_status(
            DocStatus.FAILED if commit_ok else DocStatus.PROCESSED
        )
        assert len(docs) == 1 and not other, (docs, other)
        if not commit_ok:
            failed = next(iter(docs.values()))
            # The message reaches the document list, so the operator sees why.
            assert "declined" in failed.error_msg, failed.error_msg
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_entity_deletion_reports_failure_when_the_graph_commit_is_declined(
    tmp_path, monkeypatch
):
    """A delete whose graph write did not land must not answer ``success``.

    The admin graph writers share ``_persist_graph_updates``; it used to
    ignore the storages' answers, so the API returned 200 for an entity that
    was still in the on-disk graph.
    """
    rag = _rag(tmp_path, "declined-delete")
    await rag.initialize_storages()
    try:
        await rag.acreate_entity("甲", {"description": "实体甲", "entity_type": "概念"})
        monkeypatch.setattr(
            rag.chunk_entity_relation_graph,
            "index_done_callback",
            AsyncMock(return_value=False),
        )

        result = await rag.adelete_by_entity("甲")
        assert result.status == "fail", result
        assert "declined" in result.message

        with pytest.raises(Exception) as exc:
            await rag.acreate_entity(
                "乙", {"description": "实体乙", "entity_type": "概念"}
            )
        assert "declined" in str(exc.value)
    finally:
        await rag.finalize_storages()


# ------------------------------------------------- namespace hold on failed load
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module_path,class_name,namespace,file_name",
    [
        (
            "lightrag.kg.json_kv_impl",
            "JsonKVStorage",
            "full_docs",
            "kv_store_full_docs.json",
        ),
        (
            "lightrag.kg.json_doc_status_impl",
            "JsonDocStatusStorage",
            "doc_status",
            "kv_store_doc_status.json",
        ),
    ],
)
async def test_failed_load_does_not_poison_the_namespace(
    tmp_path, monkeypatch, module_path, class_name, namespace, file_name
):
    """A storage that could not read its file must not take the data with it.

    ``initialize()`` takes the namespace load flag before reading the file. A
    transient read failure (antivirus, indexer, a malformed file) left the
    flag set, so the next instance skipped the load and its first commit
    overwrote the file with a near-empty dict.
    """
    import importlib

    from lightrag.kg.shared_storage import initialize_share_data

    initialize_share_data()
    module = importlib.import_module(module_path)
    storage_cls = getattr(module, class_name)
    real_load = module.load_json

    root = tmp_path / "kv"
    (root / "w").mkdir(parents=True)
    file = root / "w" / file_name
    keep = {"content": "keep me"} if namespace == "full_docs" else _doc_row()
    file.write_text(json.dumps({"keep-me": keep}), encoding="utf-8")
    cfg = {"working_dir": str(root)}

    def unreadable(path):
        raise PermissionError(13, "The file is open in another program")

    monkeypatch.setattr(module, "load_json", unreadable)
    broken = storage_cls(
        namespace=namespace,
        global_config=cfg,
        workspace="w",
        embedding_func=_embedding_func(8, "test-model"),
    )
    with pytest.raises(PermissionError):
        await broken.initialize()

    monkeypatch.setattr(module, "load_json", real_load)
    healthy = storage_cls(
        namespace=namespace,
        global_config=cfg,
        workspace="w",
        embedding_func=_embedding_func(8, "test-model"),
    )
    await healthy.initialize()
    assert (
        await healthy.get_by_id("keep-me") is not None
    ), "the retried instance did not load the file"

    row = {"content": "new"} if namespace == "full_docs" else _doc_row()
    await healthy.upsert({"new-row": row})
    assert await healthy.index_done_callback() is not False
    await healthy.finalize()

    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert set(on_disk) == {"keep-me", "new-row"}, on_disk.keys()


@pytest.mark.asyncio
async def test_update_flags_do_not_outlive_their_instances(tmp_path):
    """Every initialized instance registers an update flag; it must go too.

    The flag list was only ever appended to, so a server that opens and
    evicts knowledge bases grew it for the life of the process.
    """
    from lightrag.kg import shared_storage
    from lightrag.kg.json_kv_impl import JsonKVStorage

    shared_storage.initialize_share_data()
    root = tmp_path / "flags"
    root.mkdir()
    # Namespace state is process-wide: a name no other test uses isolates it.
    workspace = f"flags_{uuid4().hex[:8]}"
    for _ in range(3):
        storage = JsonKVStorage(
            namespace="full_docs",
            global_config={"working_dir": str(root)},
            workspace=workspace,
            embedding_func=_embedding_func(8, "test-model"),
        )
        await storage.initialize()
        await storage.finalize()

    flags = shared_storage._update_flags.get(f"{workspace}:full_docs")
    assert not flags, f"{len(flags)} update flags outlived their instances"


@pytest.mark.asyncio
async def test_second_finalize_does_not_release_another_instances_hold(tmp_path):
    """``finalize()`` is safe to call twice on one instance.

    The flush was idempotent but the release was not: a second call gave up a
    hold belonging to another instance, clearing the shared dict under it, and
    that instance's next commit wrote a file missing the other's rows.
    """
    from lightrag.kg.json_kv_impl import JsonKVStorage
    from lightrag.kg.shared_storage import initialize_share_data

    initialize_share_data()
    root = tmp_path / "double"
    workspace = f"double_{uuid4().hex[:8]}"
    (root / workspace).mkdir(parents=True)
    cfg = {"working_dir": str(root)}

    first = JsonKVStorage(
        namespace="full_docs",
        global_config=cfg,
        workspace=workspace,
        embedding_func=_embedding_func(8, "test-model"),
    )
    second = JsonKVStorage(
        namespace="full_docs",
        global_config=cfg,
        workspace=workspace,
        embedding_func=_embedding_func(8, "test-model"),
    )
    await first.initialize()
    await second.initialize()

    await first.upsert({"first-row": {"content": "a"}})
    await first.index_done_callback()
    await second.upsert({"second-row": {"content": "b"}})

    await first.finalize()
    await first.finalize()

    assert await second.get_by_id("first-row") is not None
    await second.index_done_callback()
    on_disk = json.loads(
        (root / workspace / "kv_store_full_docs.json").read_text(encoding="utf-8")
    )
    assert set(on_disk) == {"first-row", "second-row"}, on_disk.keys()
    await second.finalize()


# ------------------------------------------------------------- LRU eviction
@pytest.mark.asyncio
async def test_eviction_skips_a_knowledge_base_that_is_ingesting():
    """Finalizing an ingesting KB empties the dict its pipeline writes into.

    An eviction had no idea whether ingestion was running: it finalized the
    instance, the namespace's last hold dropped, ``namespace_data.clear()``
    emptied the very dict the live pipeline holds, and that pipeline's next
    commit wrote the file without the rows it had loaded.
    """
    import types

    from lightrag.api import rag_manager as rag_manager_module
    from lightrag.kg.shared_storage import initialize_share_data

    initialize_share_data()

    busy_kb, idle_kb = "evict-busy", "evict-idle"

    class _FakeRAG:
        def __init__(self, kb_id):
            self.workspace = kb_id
            self.finalized = False

        async def finalize_storages(self):
            self.finalized = True

    from collections import OrderedDict

    manager = object.__new__(rag_manager_module.RAGManager)
    # The real cache is an OrderedDict; eviction relies on its ordering.
    manager._instances = OrderedDict()
    manager._known_kbs = set()
    manager._registry_path = None
    manager.default_kb = "default"
    manager.max_instances = 2
    manager._lock = asyncio.Lock()

    busy, idle = _FakeRAG(busy_kb), _FakeRAG(idle_kb)
    manager._instances[busy_kb] = busy
    manager._instances[idle_kb] = idle
    manager._pipeline_busy = types.MethodType(
        lambda self, kb_id, rag: kb_id == busy_kb, manager
    )

    evicted = manager._evict_one_unlocked()
    assert evicted == (idle_kb, idle), evicted
    assert busy_kb in manager._instances

    # With nothing but a busy KB left, nothing is evicted rather than risk it.
    manager._pipeline_busy = types.MethodType(lambda self, kb_id, rag: True, manager)
    assert manager._evict_one_unlocked() is None
    assert len(manager._instances) == 1


@pytest.mark.asyncio
async def test_eviction_reads_the_real_busy_flag():
    """The skip is driven by the actual pipeline status, not a stub."""
    from lightrag.api.rag_manager import RAGManager
    from lightrag.kg.shared_storage import (
        get_namespace_data,
        get_namespace_lock,
        initialize_pipeline_status,
        initialize_share_data,
    )

    initialize_share_data()
    workspace = f"evict-status_{uuid4().hex[:8]}"
    await initialize_pipeline_status(workspace=workspace)
    status = await get_namespace_data("pipeline_status", workspace=workspace)
    lock = get_namespace_lock("pipeline_status", workspace=workspace)

    class _FakeRAG:
        def __init__(self):
            self.workspace = workspace

    rag = _FakeRAG()
    assert RAGManager._pipeline_busy("kb", rag) is False
    async with lock:
        status["busy"] = True
    try:
        assert RAGManager._pipeline_busy("kb", rag) is True
    finally:
        async with lock:
            status["busy"] = False


@pytest.mark.asyncio
async def test_startup_reaps_orphan_tmp_siblings(tmp_path):
    """A hard kill leaves a ``.tmp`` sibling that nothing ever removed.

    ``reap_orphan_tmp_files`` existed with no caller, so the leftovers of every
    crash accumulated in the working directory.
    """
    import os
    import time

    from lightrag.kg.json_kv_impl import JsonKVStorage
    from lightrag.kg.shared_storage import initialize_share_data

    initialize_share_data()
    root = tmp_path / "tmp-reap"
    workspace = f"reap_{uuid4().hex[:8]}"
    (root / workspace).mkdir(parents=True)
    target = root / workspace / "kv_store_full_docs.json"
    target.write_text("{}", encoding="utf-8")

    orphan = f"{target}.tmp.999.1.1"
    fresh = f"{target}.tmp.999.2.2"
    for path in (orphan, fresh):
        open(path, "w", encoding="utf-8").write("{}")
    old = time.time() - 7200
    os.utime(orphan, (old, old))

    storage = JsonKVStorage(
        namespace="full_docs",
        global_config={"working_dir": str(root)},
        workspace=workspace,
        embedding_func=_embedding_func(8, "test-model"),
    )
    await storage.initialize()
    try:
        assert not os.path.exists(orphan), "the stale tmp sibling survived startup"
        # A fresh one may belong to a live writer in another process.
        assert os.path.exists(fresh)
    finally:
        await storage.finalize()


@pytest.mark.asyncio
async def test_processed_is_written_only_after_the_stores_are_durable(
    tmp_path, monkeypatch
):
    """The status row must be the LAST thing committed, not the first.

    ``JsonDocStatusStorage.upsert`` flushes to disk inside the call, so the
    old order (status, then ``_insert_done``) made PROCESSED durable while the
    graph could still fail to commit. This records the real call order rather
    than the end state, which is what the previous test could not see.
    """
    from lightrag.kg.shared_storage import initialize_pipeline_status

    rag = _rag(tmp_path, "commit-order", chunking=True)
    await rag.initialize_storages()
    try:
        await initialize_pipeline_status(workspace=rag.workspace)
        rag._process_extract_entities = MethodType(_no_entities, rag)
        await rag.apipeline_enqueue_documents(
            input="some text for the ordering check", file_paths="order.txt"
        )

        calls: list[str] = []
        real_graph_commit = rag.chunk_entity_relation_graph.index_done_callback
        real_status_upsert = rag.doc_status.upsert

        async def graph_commit():
            calls.append("graph_commit")
            return await real_graph_commit()

        async def status_upsert(data):
            for row in data.values():
                state = row.get("status")
                label = getattr(state, "value", state)
                if label == DocStatus.PROCESSED.value:
                    calls.append("processed_written")
            return await real_status_upsert(data)

        monkeypatch.setattr(
            rag.chunk_entity_relation_graph, "index_done_callback", graph_commit
        )
        monkeypatch.setattr(rag.doc_status, "upsert", status_upsert)

        await rag.apipeline_process_enqueue_documents()

        assert "processed_written" in calls, calls
        assert "graph_commit" in calls, calls
        assert calls.index("graph_commit") < calls.index(
            "processed_written"
        ), f"PROCESSED was written before the graph commit landed: {calls}"
    finally:
        await rag.finalize_storages()
