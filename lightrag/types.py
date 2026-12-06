from __future__ import annotations

from pydantic import BaseModel
from typing import Any, Optional


class GPTKeywordExtractionFormat(BaseModel):
    high_level_keywords: list[str]
    low_level_keywords: list[str]


class ExtractedEntityRecord(BaseModel):
    """One entity as the JSON extraction mode asks the model to return it."""

    entity_name: str
    entity_type: str = "Other"
    description: str = ""


class ExtractedRelationRecord(BaseModel):
    """One relation as the JSON extraction mode asks the model to return it."""

    source_entity: str
    target_entity: str
    relationship_keywords: str = ""
    description: str = ""


class EntityExtractionResult(BaseModel):
    """Whole-document extraction result in JSON mode.

    Mirrors the delimiter format's two record kinds. Both lists default to
    empty so a model that emits only entities, or only relations, still parses.
    """

    entities: list[ExtractedEntityRecord] = []
    relations: list[ExtractedRelationRecord] = []


class KnowledgeGraphNode(BaseModel):
    id: str
    labels: list[str]
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraphEdge(BaseModel):
    id: str
    type: Optional[str]
    source: str  # id of source node
    target: str  # id of target node
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraph(BaseModel):
    nodes: list[KnowledgeGraphNode] = []
    edges: list[KnowledgeGraphEdge] = []
    is_truncated: bool = False
    # 该知识库全部已解析文档的 file_path（前端文件筛选用）
    file_paths: list[str] = []
