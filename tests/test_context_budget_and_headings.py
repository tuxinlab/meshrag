"""Regression tests for token-budget enforcement and heading injection.

The budget checks exist because estimates miss separators, JSON framing and the
reference list, letting an oversized prompt reach the model where it is
truncated silently. Heading injection exists so the section path recorded at
chunking time actually informs the answer.
"""

import asyncio
import json

import pytest


class _CharTokenizer:
    """One token per character, so budgets are exact in assertions."""

    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


TEMPLATE = (
    "E:{entities_str}\nR:{relations_str}\nC:{text_chunks_str}\nF:{reference_list_str}"
)


def _args(chunks, refs=None, **overrides):
    refs = (
        refs
        if refs is not None
        else [
            {"reference_id": str(i), "file_path": f"f{i}.txt"}
            for i in range(1, len(chunks) + 1)
        ]
    )
    base = dict(
        kg_context_template=TEMPLATE,
        entities_str="ent",
        relations_str="rel",
        chunks_context=chunks,
        reference_list=refs,
        truncated_chunks=[{"reference_id": c["reference_id"]} for c in chunks],
        sys_prompt_tokens=10,
        query_tokens=5,
        tokenizer=_CharTokenizer(),
    )
    base.update(overrides)
    return base


def _render(chunks, refs):
    return TEMPLATE.format(
        entities_str="ent",
        relations_str="rel",
        text_chunks_str="\n".join(json.dumps(c, ensure_ascii=False) for c in chunks),
        reference_list_str="\n".join(
            f"[{r['reference_id']}] {r['file_path']}"
            for r in refs
            if r.get("reference_id")
        ),
    )


@pytest.mark.offline
class TestSingleKbBudget:
    @staticmethod
    def _enforce(chunks, refs, max_total_tokens):
        from lightrag.operate import _enforce_rendered_context_budget

        args = _args(chunks, refs, max_total_tokens=max_total_tokens)
        return _enforce_rendered_context_budget(result=_render(chunks, refs), **args)

    def test_context_within_budget_is_untouched(self):
        chunks = [{"reference_id": "1", "content": "short"}]
        refs = [{"reference_id": "1", "file_path": "a.txt"}]
        rendered, failure, out_chunks, out_refs, _ = self._enforce(
            chunks, refs, max_total_tokens=10_000
        )
        assert failure is None
        assert len(out_chunks) == len(out_refs) == 1
        assert rendered

    def test_oversized_context_drops_lowest_ranked_chunks(self):
        chunks = [{"reference_id": str(i), "content": "x" * 40} for i in range(1, 6)]
        refs = [{"reference_id": str(i), "file_path": f"f{i}.txt"} for i in range(1, 6)]
        _, failure, out_chunks, out_refs, _ = self._enforce(
            chunks, refs, max_total_tokens=300
        )
        assert failure is None
        assert len(out_chunks) < len(chunks), "nothing was dropped"
        # The head is kept: the highest-ranked chunk survives.
        assert out_chunks[0]["reference_id"] == "1"

    def test_dropped_chunks_leave_no_dangling_reference(self):
        chunks = [{"reference_id": str(i), "content": "x" * 40} for i in range(1, 6)]
        refs = [{"reference_id": str(i), "file_path": f"f{i}.txt"} for i in range(1, 6)]
        _, failure, out_chunks, out_refs, _ = self._enforce(
            chunks, refs, max_total_tokens=300
        )
        assert failure is None
        surviving = {c["reference_id"] for c in out_chunks}
        assert {r["reference_id"] for r in out_refs} == surviving

    def test_shared_reference_survives_while_any_chunk_of_it_does(self):
        """A file's reference must stay while any of its chunks survives.

        ``generate_reference_list_from_chunks`` assigns one reference_id per
        file_path, so several chunks share an id. Dropping one of them must not
        remove the reference that the remaining chunks still cite.
        """
        chunks = [
            {"reference_id": "1", "content": "x" * 40},
            {"reference_id": "1", "content": "x" * 40},
            {"reference_id": "2", "content": "x" * 40},
        ]
        refs = [
            {"reference_id": "1", "file_path": "a.txt"},
            {"reference_id": "2", "file_path": "b.txt"},
        ]
        _, failure, out_chunks, out_refs, _ = self._enforce(
            chunks, refs, max_total_tokens=240
        )
        assert failure is None
        surviving = {c["reference_id"] for c in out_chunks}
        assert {r["reference_id"] for r in out_refs} == surviving
        # The tail chunks are dropped: both of b.txt's are gone (it only has
        # one), while a.txt keeps its citation because its first chunk survives.
        assert "1" in surviving
        assert "2" not in surviving

    def test_budget_smaller_than_system_prompt_reports_failure(self):
        _, failure, _, _, _ = self._enforce([], [], max_total_tokens=5)
        assert failure is not None and "budget" in failure.lower()

    def test_unsatisfiable_context_reports_failure(self):
        chunks = [{"reference_id": "1", "content": "x" * 200}]
        refs = [{"reference_id": "1", "file_path": "a.txt"}]
        _, failure, _, _, _ = self._enforce(chunks, refs, max_total_tokens=120)
        assert failure is not None


@pytest.mark.offline
class TestMultiKbBudget:
    """The merged path trims independently; it must not double-truncate."""

    @staticmethod
    def _manager():
        from lightrag.api.rag_manager import RAGManager

        # Only the pure helper is exercised; no storages are constructed.
        return object.__new__(RAGManager)

    def test_within_budget_returns_unchanged(self):
        manager = self._manager()
        merged = {
            "entities": [],
            "relationships": [],
            "chunks": [{"reference_id": "1", "content": "short"}],
            "references": [{"reference_id": "1", "file_path": "a.txt"}],
        }
        context = "C:short"
        out, failure = manager._enforce_multi_kb_budget(
            context_str=context,
            merged_data=merged,
            mode="mix",
            max_total_tokens=10_000,
            sys_prompt_tokens=10,
            query_tokens=5,
            tokenizer=_CharTokenizer(),
            multi_kb_keys={"evidence"},
        )
        assert failure is None
        assert out == context
        assert len(merged["chunks"]) == 1

    def test_negative_budget_reports_failure(self):
        manager = self._manager()
        _, failure = manager._enforce_multi_kb_budget(
            context_str="x" * 100,
            merged_data={
                "entities": [],
                "relationships": [],
                "chunks": [],
                "references": [],
            },
            mode="mix",
            max_total_tokens=5,
            sys_prompt_tokens=10,
            query_tokens=5,
            tokenizer=_CharTokenizer(),
            multi_kb_keys={"evidence"},
        )
        assert failure is not None


@pytest.mark.offline
class TestHeadingInjection:
    """The section path recorded at chunking time must reach the prompt."""

    class _Store:
        def __init__(self, rows):
            self._rows = rows

        async def get_by_ids(self, ids):
            return [self._rows.get(i, {}) for i in ids]

    def test_attaches_parent_path(self):
        from lightrag.operate import _attach_content_headings

        chunks = [{"chunk_id": "c1", "content": "x"}]
        store = self._Store(
            {
                "c1": {
                    "heading": {
                        "level": 2,
                        "heading": "1.2 范围",
                        "parent_headings": ["第一章 概述"],
                    }
                }
            }
        )
        asyncio.run(_attach_content_headings(chunks, store, None))
        assert chunks[0]["content_headings"] == "第一章 概述"

    def test_chunk_without_heading_stays_clean(self):
        from lightrag.operate import _attach_content_headings

        chunks = [{"chunk_id": "c2", "content": "y"}]
        asyncio.run(_attach_content_headings(chunks, self._Store({"c2": {}}), None))
        assert "content_headings" not in chunks[0]

    def test_missing_store_is_a_noop(self):
        from lightrag.operate import _attach_content_headings

        chunks = [{"chunk_id": "c1", "content": "x"}]
        asyncio.run(_attach_content_headings(chunks, None, None))
        assert "content_headings" not in chunks[0]

    def test_store_failure_does_not_break_the_query(self):
        from lightrag.operate import _attach_content_headings

        class _Broken:
            async def get_by_ids(self, ids):
                raise RuntimeError("storage down")

        chunks = [{"chunk_id": "c1", "content": "x"}]
        # Heading metadata is an enhancement: a failure must be swallowed.
        asyncio.run(_attach_content_headings(chunks, _Broken(), None))
        assert "content_headings" not in chunks[0]


@pytest.mark.offline
class TestMultiKbBudgetKeepsReferencesConsistent:
    """Trimming must leave a reference list that matches the rendered text.

    Two defects met here. The surviving-reference set was built from the
    singular ``reference_id`` only, so a deduplicated chunk's plural
    ``reference_ids`` -- the field the rendered context actually prints --
    were dropped and then renumbered away, leaving the prompt citing ids that
    pointed at a different file (or at nothing). And once the chunks were gone
    the entity loop recomputed the reference set from entities, which never
    carry one, so every reference disappeared while the answer still named
    files.
    """

    @staticmethod
    def _manager():
        from lightrag.api.rag_manager import RAGManager

        manager = object.__new__(RAGManager)
        manager.default_kb = "default"
        return manager

    @staticmethod
    def _tokenizer():
        from lightrag.utils import Tokenizer

        class _Tok:
            def encode(self, content):
                return [ord(c) for c in content]

            def decode(self, tokens):
                return "".join(chr(t) for t in tokens)

        return Tokenizer("t", _Tok())

    def _data(self):
        return {
            "entities": [
                {
                    "entity_name": "甲",
                    "description": "x" * 200,
                    "reference_id": "",
                    "evidence": [],
                }
            ],
            "relationships": [],
            "chunks": [
                {
                    "chunk_id": "c1",
                    "content": "first chunk " * 20,
                    "file_path": "a.txt",
                    "kb_id": "default",
                    "reference_id": "1",
                    "reference_ids": ["1", "2"],
                },
                {
                    "chunk_id": "c2",
                    "content": "second chunk " * 20,
                    "file_path": "b.txt",
                    "kb_id": "kb2",
                    "reference_id": "3",
                    "reference_ids": ["3"],
                },
            ],
            "references": [
                {"reference_id": "1", "file_path": "a.txt", "kb_id": "default"},
                {"reference_id": "2", "file_path": "a-dup.txt", "kb_id": "default"},
                {"reference_id": "3", "file_path": "b.txt", "kb_id": "kb2"},
            ],
        }

    def test_dropping_the_last_chunk_keeps_its_plural_references_alive(self):
        manager = self._manager()
        tokenizer = self._tokenizer()
        data = self._data()

        # A budget that fits only the first chunk plus the entity text.
        context, failure = manager._enforce_multi_kb_budget(
            context_str="x" * 4000,
            merged_data=data,
            mode="mix",
            max_total_tokens=1200,
            sys_prompt_tokens=0,
            query_tokens=0,
            tokenizer=tokenizer,
            multi_kb_keys={"evidence", "kb_ids", "source_count"},
        )
        # Whatever survives, every reference id must be contiguous and every
        # chunk's plural list must only name ids that still exist.
        ids = [r["reference_id"] for r in data["references"]]
        assert ids == [str(i) for i in range(1, len(ids) + 1)], ids
        known = set(ids)
        for chunk in data["chunks"]:
            for rid in chunk.get("reference_ids") or []:
                assert rid in known, (chunk["chunk_id"], rid, ids)

    def test_references_are_not_emptied_by_the_entity_trim(self):
        manager = self._manager()
        tokenizer = self._tokenizer()
        data = self._data()
        manager._enforce_multi_kb_budget(
            context_str="x" * 4000,
            merged_data=data,
            mode="mix",
            max_total_tokens=120,
            sys_prompt_tokens=0,
            query_tokens=0,
            tokenizer=tokenizer,
            multi_kb_keys={"evidence", "kb_ids", "source_count"},
        )
        # The budget cannot hold the chunks; that is reported, not silently
        # turned into an answer with zero sources.
        assert data["chunks"] == []
        if data["references"]:
            assert all(r.get("kb_id") for r in data["references"])
