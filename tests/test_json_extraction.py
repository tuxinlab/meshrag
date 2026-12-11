"""Regression tests for JSON-mode entity extraction (batch 3).

The parser has to produce records that are *field-compatible* with the
delimiter path: the merge stage reads ``weight``/``keywords`` off relations and
expects normalized entity types, so a JSON record missing either used to crash
ingestion with ``KeyError: 'weight'``.
"""

import asyncio

import pytest

from lightrag.operate import (
    _looks_like_json_extraction_result,
    _process_json_extraction_result,
)
from lightrag.prompt import PROMPTS


def _parse(payload: str):
    return asyncio.run(_process_json_extraction_result(payload, "chunk-1", 42, "f.txt"))


@pytest.mark.offline
class TestJsonExtractionParser:
    def test_parses_entities_and_relations(self):
        nodes, edges = _parse(
            """{"entities": [
                 {"entity_name": "Alice", "entity_type": "Person", "description": "An engineer."}
               ], "relations": [
                 {"source_entity": "Alice", "target_entity": "ACME",
                  "relationship_keywords": "employment", "description": "Alice works at ACME."}
               ]}"""
        )
        assert list(nodes) == ["Alice"]
        assert len(edges) == 1
        edge = next(iter(edges.values()))[0]
        assert edge["src_id"] == "Alice" and edge["tgt_id"] == "ACME"
        assert edge["description"] == "Alice works at ACME."
        assert edge["source_id"] == "chunk-1"
        assert edge["file_path"] == "f.txt"

    def test_relation_records_carry_weight_and_keywords(self):
        # The merge stage sums `weight` and reads `keywords`; a record without
        # them raises KeyError during ingestion (the bug this pins).
        _, edges = _parse(
            """{"entities": [], "relations": [
                 {"source_entity": "A", "target_entity": "B",
                  "relationship_keywords": "k1,k2", "description": "A relates to B."}
               ]}"""
        )
        edge = next(iter(edges.values()))[0]
        assert edge["weight"] == 1.0
        assert edge["keywords"] == "k1,k2"
        assert "relationship_keywords" not in edge

    def test_entity_type_is_normalized_like_delimiter_mode(self):
        # The delimiter path lowercases, strips spaces and takes the first token
        # of a comma list; JSON mode must match or the same document yields
        # differently-typed nodes depending on the mode.
        nodes, _ = _parse(
            """{"entities": [
                 {"entity_name": " Alice ", "entity_type": "Person, Organization",
                  "description": "d"},
                 {"entity_name": "Bob", "entity_type": "Sprcial Type", "description": "d"}
               ], "relations": []}"""
        )
        assert nodes["Alice"][0]["entity_type"] == "person"
        assert nodes["Bob"][0]["entity_type"] == "sprcialtype"

    def test_truncated_json_is_repaired_not_dropped(self):
        # json_repair handles a dangling comma / missing brace; losing a whole
        # chunk's extraction over a syntax slip is the failure being avoided.
        nodes, _ = _parse(
            '{"entities": [{"entity_name": "Acme", "entity_type": "Organization",'
            ' "description": "d",}], "relations": []'
        )
        assert list(nodes) == ["Acme"]

    def test_near_miss_keys_are_accepted(self):
        nodes, edges = _parse(
            """{"entity": [{"name": "Mars", "entity_type": "Location", "description": "d"}],
                "relationships": [{"source": "Mars", "target": "Sun",
                                   "keywords": ["orbit"], "description": "Mars orbits the Sun."}]}"""
        )
        assert list(nodes) == ["Mars"]
        assert next(iter(edges.values()))[0]["keywords"] == "orbit"

    def test_records_without_description_are_dropped(self):
        # No description means no retrievable text, and an empty relation
        # description breaks the merge phase's summarization.
        nodes, edges = _parse(
            """{"entities": [{"entity_name": "X", "entity_type": "Thing"}],
                "relations": [{"source_entity": "X", "target_entity": "Y",
                               "relationship_keywords": "k", "description": "  "}]}"""
        )
        assert nodes == {} and edges == {}

    def test_non_object_payload_yields_nothing(self):
        nodes, edges = _parse('["not", "an", "object"]')
        assert nodes == {} and edges == {}

    def test_handles_chinese_names(self):
        nodes, edges = _parse(
            """{"entities": [
                 {"entity_name": "字节跳动", "entity_type": "Organization", "description": "科技公司"},
                 {"entity_name": "张一鸣", "entity_type": "Person", "description": "创始人"}
               ], "relations": [
                 {"source_entity": "张一鸣", "target_entity": "字节跳动",
                  "relationship_keywords": "创立", "description": "张一鸣创立了字节跳动。"}
               ]}"""
        )
        assert set(nodes) == {"字节跳动", "张一鸣"}
        edge = next(iter(edges.values()))[0]
        assert edge["description"] == "张一鸣创立了字节跳动。"


@pytest.mark.offline
class TestExtractionFormatDetection:
    """Cached responses outlive configuration changes, so parsing is per-response."""

    def test_detects_json(self):
        assert _looks_like_json_extraction_result('{"entities": []}')
        assert _looks_like_json_extraction_result('  \n {"entities": []}')
        assert _looks_like_json_extraction_result("[{}]")

    def test_detects_delimiter_format(self):
        assert not _looks_like_json_extraction_result(
            "entity<|#|>A<|#|>Person<|#|>d\n<|COMPLETE|>"
        )

    def test_detects_prose_refusal(self):
        assert not _looks_like_json_extraction_result(
            "Sorry, I cannot help with that request."
        )


@pytest.mark.offline
class TestJsonPrompts:
    def test_prompts_exist_and_format(self):
        ctx = dict(
            entity_types="Person, Organization",
            examples="\n".join(PROMPTS["entity_extraction_json_examples"]),
            language="Chinese",
        )
        system = PROMPTS["entity_extraction_json_system_prompt"].format(**ctx)
        assert '"entities"' in system and '"relations"' in system
        assert ctx["entity_types"] in system

        user = PROMPTS["entity_extraction_json_user_prompt"].format(
            **{**ctx, "input_text": "some text"}
        )
        assert "some text" in user

    def test_example_is_labelled_as_format_only(self):
        # Models were observed copying example entities into their output.
        system = PROMPTS["entity_extraction_json_system_prompt"].format(
            entity_types="Person", examples="EXAMPLE", language="English"
        )
        assert "Never copy its names" in system
