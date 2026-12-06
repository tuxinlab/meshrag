"""Regression tests for native DOCX parsing and paragraph-semantic chunking.

Covers the batch-4 contract: a DOCX parsed natively keeps its heading levels in
a sidecar, the P chunker splits on those headings (never mixing two sections),
and every other path still uses fixed-window chunking.
"""

import asyncio
import json
import os
import tempfile

import pytest

from lightrag.chunker.paragraph_semantic import chunking_by_paragraph_semantic
from lightrag.utils import TokenBudgetError, Tokenizer, TokenSpan


class _CharTokenizer:
    """One token per character: makes budgets exact and assertions readable."""

    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _tokenizer() -> Tokenizer:
    return Tokenizer(model_name="char", tokenizer=_CharTokenizer())


def _make_docx(path: str, sections: list[tuple[str, int, str]]) -> None:
    """Write a DOCX with (heading, level, body) sections."""
    from docx import Document

    doc = Document()
    for heading, level, body in sections:
        doc.add_heading(heading, level=level)
        doc.add_paragraph(body)
    doc.save(path)


async def _parse_docx(path: str, parsed_root: str):
    from lightrag.parser.base import ParseContext
    from lightrag.parser.docx.parser import NativeDocxParser

    class _Rag:
        """No _persist_parsed_full_docs: the optional hook must be skipped."""

    ctx = ParseContext(
        rag=_Rag(),
        doc_id="doc-test",
        file_path=path,
        content_data={"source_file": path},
        parsed_root=parsed_root,
    )
    return await NativeDocxParser().parse(ctx)


@pytest.mark.offline
class TestTokenizerSplitContract:
    """The encode-verified contract P chunking relies on."""

    def test_truncate_fits_budget(self):
        tk = _tokenizer()
        span = tk.truncate_by_token_limit("abcdefghij", 4)
        assert isinstance(span, TokenSpan)
        assert span.token_count <= 4
        assert "abcdefghij"[span.start : span.end] == "abcd"
        assert len(tk.encode("abcdefghij"[span.start : span.end])) == span.token_count

    def test_split_covers_content_without_gaps(self):
        tk = _tokenizer()
        content = "abcdefghij"
        spans = tk.split_by_token_limit(content, 4, 0)
        assert "".join(content[s.start : s.end] for s in spans) == content
        assert all(s.token_count <= 4 for s in spans)
        # Every span re-encodes to exactly its reported count.
        for s in spans:
            assert len(tk.encode(content[s.start : s.end])) == s.token_count

    def test_split_never_returns_empty_spans(self):
        tk = _tokenizer()
        spans = tk.split_by_token_limit("abcdefg", 3, 0)
        assert all(s.end > s.start for s in spans)

    def test_budget_below_one_code_point_raises(self):
        class _MultiTokenTok(_CharTokenizer):
            def encode(self, content):
                # Every character costs 5 tokens.
                return [ord(c) for c in content for _ in range(5)]

        tk = Tokenizer(model_name="multi", tokenizer=_MultiTokenTok())
        with pytest.raises(TokenBudgetError):
            tk.truncate_by_token_limit("abc", 2)


@pytest.mark.offline
class TestNativeDocxParse:
    def test_preserves_heading_levels(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "spec.docx")
        _make_docx(
            path,
            [
                ("第一章 概述", 1, "系统概述内容。"),
                ("1.1 目标", 2, "设计目标内容。"),
            ],
        )
        result = asyncio.run(_parse_docx(path, d))

        assert result.parse_format == "lightrag"
        # Heading levels survive as markdown markers; the old python-docx path
        # flattened them into plain text.
        assert "# 第一章 概述" in result.content
        assert "## 1.1 目标" in result.content

    def test_writes_blocks_sidecar(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "spec.docx")
        _make_docx(path, [("第一章 概述", 1, "内容。" * 20)])
        result = asyncio.run(_parse_docx(path, d))

        assert result.blocks_path
        blocks = os.path.join(d, "spec.parsed", "spec.blocks.jsonl")
        assert os.path.exists(blocks)
        rows = [
            json.loads(line)
            for line in open(blocks, encoding="utf-8").read().splitlines()
            if line.strip()
        ]
        assert rows[0]["type"] == "meta"
        assert any(r["type"] == "content" for r in rows[1:])

    def test_table_becomes_structured_block(self):
        from docx import Document

        d = tempfile.mkdtemp()
        path = os.path.join(d, "withtable.docx")
        doc = Document()
        doc.add_heading("表格章节", level=1)
        doc.add_paragraph("下表列出模块职责。")
        t = doc.add_table(rows=2, cols=2)
        t.cell(0, 0).text = "模块"
        t.cell(0, 1).text = "职责"
        t.cell(1, 0).text = "解析器"
        t.cell(1, 1).text = "提取内容"
        doc.save(path)

        result = asyncio.run(_parse_docx(path, d))
        assert "<table" in result.content


@pytest.mark.offline
class TestParagraphSemanticChunking:
    @staticmethod
    def _chunk(path: str, d: str, size: int):
        result = asyncio.run(_parse_docx(path, d))
        return chunking_by_paragraph_semantic(
            _tokenizer(),
            result.content or "",
            size,
            blocks_path=str(result.blocks_path),
            doc_id="doc-test",
        )

    def test_each_chunk_carries_its_heading(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "a.docx")
        _make_docx(
            path,
            [
                ("第一章 架构", 1, "架构内容。" * 30),
                ("第二章 存储", 1, "存储内容。" * 30),
            ],
        )
        chunks = self._chunk(path, d, 200)

        headings = [(c.get("heading") or {}).get("heading") for c in chunks]
        assert "第一章 架构" in headings
        assert "第二章 存储" in headings

    def test_sections_are_not_mixed_across_chunks(self):
        # The property that motivates P at all: a chunk must not contain text
        # from two different top-level sections.
        d = tempfile.mkdtemp()
        path = os.path.join(d, "b.docx")
        _make_docx(
            path,
            [
                ("第一章 甲", 1, "甲节内容。" * 40),
                ("第二章 乙", 1, "乙节内容。" * 40),
            ],
        )
        chunks = self._chunk(path, d, 200)

        for chunk in chunks:
            body = chunk["content"]
            assert not ("甲节内容" in body and "乙节内容" in body), (
                "a chunk mixed content from two sections"
            )

    def test_subheading_inherits_parent_breadcrumb(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "c.docx")
        _make_docx(
            path,
            [
                ("第一章 顶层", 1, "顶层内容。" * 20),
                ("1.1 子节", 2, "子节内容。" * 40),
            ],
        )
        chunks = self._chunk(path, d, 150)

        # A long sub-section is split further, and each part keeps the heading
        # (with a "[part N]" suffix) plus the parent breadcrumb.
        sub = [
            c
            for c in chunks
            if str((c.get("heading") or {}).get("heading", "")).startswith("1.1 子节")
        ]
        assert sub, "the sub-heading did not get its own chunk"
        for chunk in sub:
            assert "第一章 顶层" in chunk["heading"].get("parent_headings", [])


@pytest.mark.offline
class TestChunkingStrategySelection:
    def test_default_strategy_is_fixed(self, monkeypatch):
        monkeypatch.delenv("CHUNKING_STRATEGY", raising=False)
        from lightrag.lightrag import LightRAG

        # Only the field default matters here; constructing LightRAG would need
        # a full environment, so read the factory's default directly.
        default = LightRAG.__dataclass_fields__["chunking_strategy"].default_factory
        assert default() == "F"

    def test_strategy_is_read_from_env(self, monkeypatch):
        monkeypatch.setenv("CHUNKING_STRATEGY", "p")
        from lightrag.lightrag import LightRAG

        default = LightRAG.__dataclass_fields__["chunking_strategy"].default_factory
        assert default() == "P"

    def test_missing_sidecar_falls_back(self):
        # With no sidecar the P chunker is not reached; the caller's fixed
        # chunker runs instead. Verified through the resolver contract.
        from lightrag.lightrag import LightRAG

        resolver = LightRAG._resolve_sidecar_blocks_path
        assert resolver(object(), None) is None
        assert resolver(object(), "") is None
