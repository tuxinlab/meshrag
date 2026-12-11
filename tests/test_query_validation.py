"""Query-length contract shared by the server and the WebUI.

``lightrag/query_validation.py`` and ``lightrag_webui/src/lib/utils.ts`` both
implement the same "is this query worth retrieving on" rule. If they drift, the
UI either blocks a query the server would accept or lets one through only for it
to come back as a 400. The range tables used to drift silently — the Python
comment pointed at a ``src/utils/queryValidation.ts`` that does not exist and at
a synchronisation test that was never written, so the frontend was three blocks
behind and also counted whitespace differently.

These tests make the contract executable: the tables must be identical, and the
weight functions must agree on a shared set of samples.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lightrag.query_validation import (
    EmptyQueryError,
    RAGQueryTooShortError,
    _WIDE_CODEPOINT_RANGES,
    meets_min_rag_query_weight,
    rag_query_weight,
    validate_query_not_empty,
    validate_rag_query,
)

pytestmark = pytest.mark.offline

UTILS_TS = (
    Path(__file__).resolve().parents[1] / "lightrag_webui" / "src" / "lib" / "utils.ts"
)

_RANGE_PAIR = re.compile(r"\[0x([0-9a-fA-F]+),\s*0x([0-9a-fA-F]+)\]")


def _frontend_ranges() -> list[tuple[int, int]]:
    """Parse the WIDE_RANGES literal out of the TypeScript source."""
    source = UTILS_TS.read_text(encoding="utf-8")
    marker = "WIDE_RANGES: ReadonlyArray<readonly [number, number]> = ["
    assert marker in source, "WIDE_RANGES literal not found in utils.ts"
    body = source.split(marker, 1)[1].split("\n]", 1)[0]
    return [(int(lo, 16), int(hi, 16)) for lo, hi in _RANGE_PAIR.findall(body)]


def test_the_frontend_range_table_matches_this_one():
    """The two wide-character tables must be identical, block for block."""
    assert sorted(_frontend_ranges()) == sorted(_WIDE_CODEPOINT_RANGES)


def test_the_frontend_comment_points_at_a_file_that_exists():
    """A comment naming a non-existent file is how the tables drifted before."""
    source = (
        Path(__file__).resolve().parents[1] / "lightrag" / "query_validation.py"
    ).read_text(encoding="utf-8")
    for relative in re.findall(r"``(lightrag_webui/[\w/]+\.ts)``", source):
        assert (
            Path(__file__).resolve().parents[1] / relative
        ).exists(), f"query_validation.py points at missing {relative}"


# ──────────────────────────────────────────────
# Weight semantics
# ──────────────────────────────────────────────


class TestRagQueryWeight:
    def test_ascii_counts_one_each(self):
        assert rag_query_weight("abc") == 3

    def test_internal_whitespace_counts_one(self):
        # The frontend previously skipped whitespace, so "a b" weighed 2 there
        # and 3 here: the UI let through a query the server rejected.
        assert rag_query_weight("a b") == 3
        assert rag_query_weight("what is rag") == 11

    def test_outer_whitespace_is_trimmed(self):
        assert rag_query_weight("  ab  ") == 2

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("红烧", 4),
            ("知识图谱", 8),
            ("テスト", 6),
            ("한글", 4),
            ("\u1100\u1161", 4),  # Hangul Jamo, the block an older table cut short
            ("\u16fe0\u1b000", 4),  # Ideographic symbols / kana extensions
            ("\U00020000\U00020001", 4),  # CJK Extension B, outside the BMP
        ],
    )
    def test_wide_blocks_count_two(self, text, expected):
        assert rag_query_weight(text) == expected

    def test_empty_is_zero(self):
        assert rag_query_weight("") == 0
        assert rag_query_weight("   ") == 0


class TestMinimumContract:
    def test_short_circuit_agrees_with_full_walk(self):
        samples = [
            "",
            " ",
            "a",
            "ab",
            "abc",
            "红烧",
            "a b",
            "what is rag",
            "\u1100\u1161",
            "\U00020000",
            "\U00020000\U00020001",
        ]
        for sample in samples:
            assert meets_min_rag_query_weight(sample) == (
                rag_query_weight(sample) >= 3
            ), sample

    def test_two_character_chinese_is_accepted(self):
        assert validate_rag_query("红烧") == "红烧"

    def test_single_ascii_character_is_rejected(self):
        with pytest.raises(RAGQueryTooShortError):
            validate_rag_query("a")

    def test_whitespace_only_is_rejected_as_empty(self):
        with pytest.raises(EmptyQueryError):
            validate_query_not_empty("   ")

    def test_validation_trims_the_returned_query(self):
        assert validate_rag_query("  abc  ") == "abc"
