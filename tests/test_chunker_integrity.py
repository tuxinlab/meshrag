"""Regression tests for chunker defects that corrupted or multiplied chunks.

Every other part of the pipeline trusts a chunk's ``content``: it is
embedded, stored, sent for entity extraction and quoted back to the user.
These cases produced either a corrupted character or an explosion of
degenerate chunks, silently.
"""

import json
import os
import tempfile

import pytest

from lightrag.utils import Tokenizer

cl100k = pytest.importorskip("tiktoken")


class _CharTokenizerImpl:
    """One token per character: exact budgets, readable assertions."""

    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


class _Cl100kTokenizerImpl:
    """A real BPE tokenizer: the only way to exercise multi-byte splits."""

    def __init__(self):
        self._enc = cl100k.get_encoding("cl100k_base")

    def encode(self, content):
        return self._enc.encode(content)

    def decode(self, tokens):
        return self._enc.decode(tokens)


def _char_tokenizer() -> Tokenizer:
    return Tokenizer(model_name="char", tokenizer=_CharTokenizerImpl())


def _cl100k_tokenizer() -> Tokenizer:
    return Tokenizer(model_name="cl100k", tokenizer=_Cl100kTokenizerImpl())


@pytest.mark.offline
class TestDelimiterSplittingSkipsEmptySegments:
    """A leading, trailing or doubled delimiter must not make a chunk."""

    def test_leading_delimiter_makes_no_empty_chunk(self):
        from lightrag.chunker.token_size import chunking_by_token_size

        chunks = chunking_by_token_size(
            _char_tokenizer(),
            "\n\nalpha\n\nbeta",
            split_by_character="\n\n",
            chunk_token_size=10,
            chunk_overlap_token_size=0,
        )
        assert [c["content"] for c in chunks] == ["alpha", "beta"]
        assert [c["chunk_order_index"] for c in chunks] == [0, 1]

    def test_delimiters_only_makes_no_chunks(self):
        from lightrag.chunker.token_size import chunking_by_token_size

        chunks = chunking_by_token_size(
            _char_tokenizer(),
            "\n\n",
            split_by_character="\n\n",
            chunk_token_size=10,
            chunk_overlap_token_size=0,
        )
        assert chunks == []

    def test_trailing_and_doubled_delimiters_make_no_empty_chunk(self):
        from lightrag.chunker.token_size import chunking_by_token_size

        chunks = chunking_by_token_size(
            _char_tokenizer(),
            "alpha\n\n\n\nbeta\n\n",
            split_by_character="\n\n",
            chunk_token_size=10,
            chunk_overlap_token_size=0,
        )
        assert [c["content"] for c in chunks] == ["alpha", "beta"]


@pytest.mark.offline
class TestTokenSlicesKeepCharactersWhole:
    """Decoding a token slice must not emit U+FFFD.

    ``鿿`` is three cl100k tokens, so decoding a prefix that ends inside a
    character yields a replacement character. Chunk content carrying one is
    embedded, stored and extracted from as if the document said that.
    """

    def test_prefix_and_suffix_never_split_a_character(self):
        from lightrag.chunker.paragraph_semantic import (
            _decode_token_prefix,
            _decode_token_suffix,
        )

        tokenizer = _cl100k_tokenizer()
        for text in ("鿿", "a鿿b", "中文桥接说明" * 3, "mix 中文 ascii"):
            ids = tokenizer.encode(text)
            for cut in range(len(ids) + 1):
                prefix = _decode_token_prefix(tokenizer, text, ids, cut)
                suffix = _decode_token_suffix(tokenizer, text, ids, cut)
                assert "\ufffd" not in prefix, (text, cut, prefix)
                assert "\ufffd" not in suffix, (text, cut, suffix)
                # A boundary only falls between characters.
                assert text.startswith(prefix)
                assert text.endswith(suffix)

    def test_the_plain_decode_would_have_corrupted_it(self):
        """Pin why the helper exists: the naive decode really does differ."""
        raw = cl100k.get_encoding("cl100k_base")
        text = "中文桥接说明" * 2
        ids = raw.encode(text)
        bad = [cut for cut in range(1, len(ids)) if "\ufffd" in raw.decode(ids[:cut])]
        assert bad, "expected at least one character-splitting token boundary"


@pytest.mark.offline
class TestParagraphChunkingRejectsNonPositiveChunkSize:
    """A misconfigured chunk size must fail, not produce one chunk per token."""

    def test_zero_chunk_size_is_refused(self):
        from lightrag.chunker.paragraph_semantic import chunking_by_paragraph_semantic

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.blocks.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "header",
                            "format": "json",
                            "version": "1.0",
                            "document_name": "x.docx",
                            "document_format": "docx",
                        }
                    )
                    + "\n"
                )
                f.write(
                    json.dumps(
                        {
                            "type": "content",
                            "blockid": "b1",
                            "heading": "S",
                            "level": 1,
                            "content": "正文内容" * 20,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            with pytest.raises(ValueError) as exc:
                chunking_by_paragraph_semantic(
                    _char_tokenizer(),
                    "x",
                    0,
                    blocks_path=path,
                    chunk_overlap_token_size=0,
                )
            assert "chunk_token_size" in str(exc.value)

    def test_semantic_vector_refuses_too(self):
        import asyncio

        from lightrag.chunker.semantic_vector import chunking_by_semantic_vector

        # The function needs an embedding pipeline; the size check runs before
        # any of that is touched, so a bare call is enough to see the refusal.
        with pytest.raises(ValueError) as exc:
            asyncio.run(
                chunking_by_semantic_vector(
                    _char_tokenizer(), "正文内容" * 20, 0, embedding_func=None
                )
            )
        assert "chunk_token_size" in str(exc.value)
