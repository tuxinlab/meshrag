import asyncio
import base64
import os
import zlib
from typing import Any, final
from dataclasses import dataclass
import numpy as np
import time

from lightrag.utils import (
    logger,
    compute_mdhash_id,
    load_json,
)

from lightrag.base import BaseVectorStorage
from nano_vectordb import NanoVectorDB
from .shared_storage import (
    get_namespace_lock,
    get_update_flag,
    release_update_flag,
    set_all_update_flags,
)


@final
@dataclass
class NanoVectorDBStorage(BaseVectorStorage):
    def __post_init__(self):
        self._validate_embedding_func()
        # Initialize basic attributes
        self._client = None
        self._storage_lock = None
        self.storage_updated = None

        # Use global config value if specified, otherwise use default
        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold

        working_dir = self.global_config["working_dir"]
        if self.workspace:
            # Include workspace in the file path for data isolation
            workspace_dir = os.path.join(working_dir, self.workspace)
            self.final_namespace = f"{self.workspace}_{self.namespace}"
        else:
            # Default behavior when workspace is empty
            self.final_namespace = self.namespace
            self.workspace = ""
            workspace_dir = working_dir

        os.makedirs(workspace_dir, exist_ok=True)
        self._client_file_name = os.path.join(
            workspace_dir, f"vdb_{self.namespace}.json"
        )

        self._max_batch_size = self.global_config["embedding_batch_num"]

        # A single file carries no model information in its NAME, so two models
        # with the same dimension would silently share this container. Record
        # the model in the file and refuse a container built by another one.
        #
        # This runs BEFORE the NanoVectorDB constructor: that constructor only
        # asserts on the dimension (a bare AssertionError), so a model change at
        # the same dimension would pass unnoticed and a dimension change would
        # surface as an assertion instead of an actionable error.
        from lightrag.kg.vector_space import (
            check_marker,
            warn_if_marker_absent,
        )

        marker = self._read_stored_marker()
        check_marker(
            marker,
            self.embedding_func,
            container=self._client_file_name,
            workspace=self.workspace,
        )
        warn_if_marker_absent(
            marker,
            self.embedding_func,
            container=self._client_file_name,
            workspace=self.workspace,
        )

        # 延迟删除队列：NanoVectorDB.delete() 内部执行 np.delete(matrix, idx,
        # axis=0)，每次都是整张矩阵复制。merge 阶段按关系逐条删除会把这一步
        # 变成 O(N²) 的矩阵拷贝（实测可占 89% CPU）。这里只累积 id，在
        # index_done_callback 时一次性删除，把 N 次拷贝降为 1 次。
        self._pending_deletes: set[str] = set()

        self._client = NanoVectorDB(
            self.embedding_func.embedding_dim,
            storage_file=self._client_file_name,
        )

    def _read_stored_marker(self) -> dict | None:
        """Read this file's embedding-space marker, if it has one.

        Read from the raw file rather than the client's in-memory storage so a
        marker written by a previous process is seen before any client call.
        """
        try:
            data = load_json(self._client_file_name)
        except Exception as e:
            logger.warning(
                f"[{self.workspace}] Could not read vector storage marker from "
                f"{self._client_file_name}: {e}"
            )
            return None
        if not isinstance(data, dict):
            return None
        marker = {
            key: data.get(key)
            for key in ("lightrag_embedding_model", "lightrag_embedding_dim")
            if data.get(key) is not None
        }
        return marker or None

    async def initialize(self):
        """Initialize storage data"""
        # Get the update flag for cross-process update notification
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        # Get the storage lock for use in other methods
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )


    async def finalize(self):
        """Release this instance's update flag from process-wide state.

        The flag is registered when the storage initializes and was never
        unregistered, so each knowledge base opened and then evicted or
        deleted left one behind for the life of the process.
        """
        await release_update_flag(
            self.namespace, self.storage_updated, workspace=self.workspace
        )

    async def _get_client(self):
        """Check if the storage should be reloaded"""
        # Acquire lock to prevent concurrent read and write
        async with self._storage_lock:
            # Check if data needs to be reloaded
            if self.storage_updated.value:
                logger.info(
                    f"[{self.workspace}] Process {os.getpid()} reloading {self.namespace} due to update by another process"
                )
                # Reload data
                self._client = NanoVectorDB(
                    self.embedding_func.embedding_dim,
                    storage_file=self._client_file_name,
                )
                # Reset update flag
                self.storage_updated.value = False

            return self._client

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """
        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption
        """
        # logger.debug(f"[{self.workspace}] Inserting {len(data)} to {self.namespace}")
        if not data:
            return

        current_time = int(time.time())
        list_data = [
            {
                "__id__": k,
                "__created_at__": current_time,
                **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
            }
            for k, v in data.items()
        ]
        contents = [v["content"] for v in data.values()]
        batches = [
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]

        # Execute embedding outside of lock to avoid long lock times
        embedding_tasks = [self.embedding_func(batch) for batch in batches]
        embeddings_list = await asyncio.gather(*embedding_tasks)

        embeddings = np.concatenate(embeddings_list)
        if len(embeddings) == len(list_data):
            for i, d in enumerate(list_data):
                # Compress vector using Float16 + zlib + Base64 for storage optimization
                vector_f16 = embeddings[i].astype(np.float16)
                compressed_vector = zlib.compress(vector_f16.tobytes())
                encoded_vector = base64.b64encode(compressed_vector).decode("utf-8")
                d["vector"] = encoded_vector
                d["__vector__"] = embeddings[i]
            client = await self._get_client()
            results = client.upsert(datas=list_data)
            # A fresh upsert supersedes a queued deletion of the same id.
            # Ingestion rewrites every relationship as delete-then-upsert of
            # one id, so without this the commit removed the row the upsert
            # had just written -- every relationship vector, every batch.
            self._pending_deletes.difference_update(data.keys())
            return results
        else:
            # sometimes the embedding is not returned correctly. just log it.
            logger.error(
                f"[{self.workspace}] embedding is not 1-1 with data, {len(embeddings)} != {len(list_data)}"
            )

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] = None
    ) -> list[dict[str, Any]]:
        # Use provided embedding or compute it
        if query_embedding is not None:
            embedding = query_embedding
        else:
            # Execute embedding outside of lock to avoid improve cocurrent
            embedding = await self.embedding_func(
                [query], _priority=5
            )  # higher priority for query
            embedding = embedding[0]

        client = await self._get_client()
        results = client.query(
            query=embedding,
            top_k=top_k,
            better_than_threshold=self.cosine_better_than_threshold,
        )
        results = [
            {
                **{k: v for k, v in dp.items() if k != "vector"},
                "id": dp["__id__"],
                "distance": dp["__metrics__"],
                "created_at": dp.get("__created_at__"),
            }
            for dp in results
            # A queued deletion must be invisible immediately, even though the
            # matrix row is only removed at the next commit.
            if dp["__id__"] not in self._pending_deletes
        ]
        return results

    @property
    async def client_storage(self):
        client = await self._get_client()
        return getattr(client, "_NanoVectorDB__storage")

    async def delete(self, ids: list[str]):
        """Delete vectors with specified IDs

        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            ids: List of vector IDs to be deleted
        """
        try:
            # Defer the matrix mutation to index_done_callback: see
            # _pending_deletes. The id is filtered out of reads immediately, so
            # callers observe the deletion right away.
            self._pending_deletes.update(ids)
            logger.debug(
                f"[{self.workspace}] Queued {len(ids)} vector deletions from {self.namespace}"
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error while deleting vectors from {self.namespace}: {e}"
            )

    async def delete_entity(self, entity_name: str) -> None:
        """
        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption
        """

        try:
            entity_id = compute_mdhash_id(entity_name, prefix="ent-")
            logger.debug(
                f"[{self.workspace}] Attempting to delete entity {entity_name} with ID {entity_id}"
            )

            # Check if the entity exists (reads hide already-queued deletions)
            client = await self._get_client()
            if client.get([entity_id]):
                self._pending_deletes.add(entity_id)
                logger.debug(
                    f"[{self.workspace}] Queued deletion of entity {entity_name}"
                )
            else:
                logger.debug(
                    f"[{self.workspace}] Entity {entity_name} not found in storage"
                )
        except Exception as e:
            logger.error(f"[{self.workspace}] Error deleting entity {entity_name}: {e}")

    async def delete_entity_relation(self, entity_name: str) -> None:
        """
        Importance notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption
        """

        try:
            client = await self._get_client()
            storage = getattr(client, "_NanoVectorDB__storage")
            relations = [
                dp
                for dp in storage["data"]
                if (dp["src_id"] == entity_name or dp["tgt_id"] == entity_name)
                and dp["__id__"] not in self._pending_deletes
            ]
            logger.debug(
                f"[{self.workspace}] Found {len(relations)} relations for entity {entity_name}"
            )
            ids_to_delete = [relation["__id__"] for relation in relations]

            if ids_to_delete:
                self._pending_deletes.update(ids_to_delete)
                logger.debug(
                    f"[{self.workspace}] Queued deletion of {len(ids_to_delete)} "
                    f"relations for {entity_name}"
                )
            else:
                logger.debug(
                    f"[{self.workspace}] No relations found for entity {entity_name}"
                )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error deleting relations for {entity_name}: {e}"
            )

    async def index_done_callback(self) -> bool:
        """Save data to disk"""
        async with self._storage_lock:
            # Check if storage was updated by another process
            if self.storage_updated.value:
                # Storage was updated by another process, reload data instead of saving
                logger.warning(
                    f"[{self.workspace}] Storage for {self.namespace} was updated by another process, reloading..."
                )
                self._client = NanoVectorDB(
                    self.embedding_func.embedding_dim,
                    storage_file=self._client_file_name,
                )
                # The reloaded file replaces rows this process upserted since
                # its last load, so this is a declined commit (False), not a
                # success. The queued deletions are kept: a deletion is a
                # request about an id, it stays hidden from reads, and the
                # next commit applies it on top of the reloaded rows.
                # Reset update flag
                self.storage_updated.value = False
                return False  # Return error

        # Acquire lock and perform persistence
        async with self._storage_lock:
            try:
                # Apply every queued deletion in ONE matrix operation. Doing it
                # here (not per delete call) is what turns the merge phase's
                # N deletes from N full-matrix copies into a single one.
                if self._pending_deletes:
                    try:
                        self._client.delete(sorted(self._pending_deletes))
                    except Exception as delete_error:
                        logger.warning(
                            f"[{self.workspace}] Failed to apply {len(self._pending_deletes)} "
                            f"deferred deletions to {self.namespace}: {delete_error}"
                        )
                    else:
                        logger.debug(
                            f"[{self.workspace}] Applied {len(self._pending_deletes)} "
                            f"deferred deletions to {self.namespace}"
                        )
                        self._pending_deletes.clear()
                    # On failure the ids stay queued: their rows are still
                    # hidden from reads, and the next commit retries.

                # Save data to disk. NanoVectorDB.save() writes straight to
                # storage_file, so point it at a sibling tmp for the duration
                # of the write and let atomic_write publish it with a rename:
                # a crash mid-save would otherwise truncate the JSON matrix
                # and lose every vector in this namespace.
                from lightrag.file_atomic import atomic_write
                from lightrag.kg.vector_space import build_marker

                original_storage_file = self._client.storage_file
                marker = build_marker(self.embedding_func)

                def _do_save(tmp_path: str) -> None:
                    self._client.storage_file = tmp_path
                    try:
                        self._client.save()
                    finally:
                        self._client.storage_file = original_storage_file
                    if marker:
                        # NanoVectorDB owns the file format, so stamp the marker
                        # onto what it just wrote rather than trying to inject a
                        # field it does not know about.
                        _stamp_marker(tmp_path)

                def _stamp_marker(path: str) -> None:
                    import json

                    with open(path, encoding="utf-8") as f:
                        payload = json.load(f)
                    if not isinstance(payload, dict):
                        return
                    payload.update(marker)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False)

                atomic_write(original_storage_file, _do_save, workspace=self.workspace)
                # Notify other processes that data has been updated
                await set_all_update_flags(self.namespace, workspace=self.workspace)
                # Reset own update flag to avoid self-reloading
                self.storage_updated.value = False
                return True  # Return success
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error saving data for {self.namespace}: {e}"
                )
                return False  # Return error

        return True  # Return success

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get vector data by its ID

        Args:
            id: The unique identifier of the vector

        Returns:
            The vector data if found, or None if not found
        """
        client = await self._get_client()
        result = client.get([id])
        if result and result[0].get("__id__") not in self._pending_deletes:
            dp = result[0]
            return {
                **{k: v for k, v in dp.items() if k != "vector"},
                "id": dp.get("__id__"),
                "created_at": dp.get("__created_at__"),
            }
        return None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector data by their IDs

        Args:
            ids: List of unique identifiers

        Returns:
            List of vector data objects that were found
        """
        if not ids:
            return []

        client = await self._get_client()
        results = client.get(ids)
        result_map: dict[str, dict[str, Any]] = {}

        for dp in results:
            if not dp or dp.get("__id__") in self._pending_deletes:
                continue
            record = {
                **{k: v for k, v in dp.items() if k != "vector"},
                "id": dp.get("__id__"),
                "created_at": dp.get("__created_at__"),
            }
            key = record.get("id")
            if key is not None:
                result_map[str(key)] = record

        ordered_results: list[dict[str, Any] | None] = []
        for requested_id in ids:
            ordered_results.append(result_map.get(str(requested_id)))

        return ordered_results

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vectors by their IDs, returning only ID and vector data for efficiency

        Args:
            ids: List of unique identifiers

        Returns:
            Dictionary mapping IDs to their vector embeddings
            Format: {id: [vector_values], ...}
        """
        if not ids:
            return {}

        client = await self._get_client()
        results = client.get(ids)

        vectors_dict = {}
        for result in results:
            if (
                result
                and "vector" in result
                and "__id__" in result
                and result["__id__"] not in self._pending_deletes
            ):
                # Decompress vector data (Base64 + zlib + Float16 compressed)
                decoded = base64.b64decode(result["vector"])
                decompressed = zlib.decompress(decoded)
                vector_f16 = np.frombuffer(decompressed, dtype=np.float16)
                vector_f32 = vector_f16.astype(np.float32).tolist()
                vectors_dict[result["__id__"]] = vector_f32

        return vectors_dict

    async def drop(self) -> dict[str, str]:
        """Drop all vector data from storage and clean up resources

        This method will:
        1. Remove the vector database storage file if it exists
        2. Reinitialize the vector database client
        3. Update flags to notify other processes
        4. Changes is persisted to disk immediately

        This method is intended for use in scenarios where all data needs to be removed,

        Returns:
            dict[str, str]: Operation status and message
            - On success: {"status": "success", "message": "data dropped"}
            - On failure: {"status": "error", "message": "<error details>"}
        """
        try:
            async with self._storage_lock:
                # delete _client_file_name
                if os.path.exists(self._client_file_name):
                    os.remove(self._client_file_name)

                self._client = NanoVectorDB(
                    self.embedding_func.embedding_dim,
                    storage_file=self._client_file_name,
                )

                # Notify other processes that data has been updated
                await set_all_update_flags(self.namespace, workspace=self.workspace)
                # Reset own update flag to avoid self-reloading
                self.storage_updated.value = False

                logger.info(
                    f"[{self.workspace}] Process {os.getpid()} drop {self.namespace}(file:{self._client_file_name})"
                )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping {self.namespace}: {e}")
            return {"status": "error", "message": str(e)}
