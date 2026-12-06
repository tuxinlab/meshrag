"""Unified parser contract for native + external parser engines.

Every engine (native docx, mineru, docling, legacy, plus the internal
``reuse``/``passthrough`` format handlers) implements :class:`BaseParser`.
The pipeline dispatches through the registry
(:mod:`lightrag.parser.registry`) instead of a growing ``if engine == …``
chain.

Design notes:

- ``BaseParser`` carries *behaviour only* (the ``parse`` coroutine and any
  engine-private hooks).  Capability metadata (supported suffixes, queue
  group, endpoint requirements) lives in the registry's lightweight
  ``ParserSpec`` table so capability queries never import a parser
  implementation.
- ``ParseResult.to_dict()`` emits only semantically-present fields so the
  returned dict stays byte-for-byte compatible with the pre-refactor
  ``parse_native``/``parse_mineru``/``parse_docling`` return shapes (the
  worker reads these by ``.get(...)``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lightrag.sidecar.ir import IRDoc  # noqa: F401


@dataclass
class ResolvedSource:
    """The common parse preamble shared by every engine."""

    source_path: Path
    document_name: str
    parsed_dir: Path


@dataclass
class ParseContext:
    """Inputs handed to :meth:`BaseParser.parse`.

    Wraps the LightRAG instance plus the per-document handles so a parser
    does not receive a bare ``self``.  Convenience helpers lazily import
    pipeline-layer functions at call time, keeping this module import-cheap
    and free of import cycles.
    """

    rag: Any
    doc_id: str
    file_path: str
    content_data: dict[str, Any]
    # Set by the active pipeline batch when the user requests cancellation.
    # Native parsers pass it to their synchronous LLM bridge so a worker thread
    # does not remain blocked on a slow title-block judgment.
    pipeline_cancel_event: threading.Event | None = None

    # Where ``*.parsed/`` sidecars are written. ``None`` means "next to the
    # source file", which is what MeshRAG's lightweight integration uses: it
    # parses on demand and does not keep a separate archive tree.
    parsed_root: Path | None = None

    def source_path(self, parser_engine: str) -> Path:
        """Resolve the on-disk source file for this document.

        MeshRAG integration note: upstream routes this through the pipeline's
        source resolver because it archives originals under
        ``INPUT_DIR/__parsed__``. This build parses the file in place, so the
        path the caller handed over is already the answer.
        """
        raw = self.content_data.get("source_file") if self.content_data else None
        candidate = Path(raw or self.file_path)
        if candidate.is_absolute():
            return candidate
        if self.parsed_root is not None:
            return Path(self.parsed_root) / candidate
        return candidate

    def resolve(self, parser_engine: str) -> ResolvedSource:
        """Resolve ``(source_path, document_name, parsed_dir)``.

        Mirrors upstream's preamble — canonicalize the document name and derive
        the ``<base>.parsed/`` output directory — without depending on the
        pipeline layer.
        """
        source_path = self.source_path(parser_engine)
        document_name = source_path.name or f"{self.doc_id}.bin"
        parent = Path(self.parsed_root) if self.parsed_root else source_path.parent
        parsed_dir = parent / f"{Path(document_name).stem or document_name}.parsed"
        return ResolvedSource(source_path, document_name, parsed_dir)

    async def archive_source(self, source_path: str) -> str | None:
        """No-op: MeshRAG keeps the uploaded file where the caller put it."""
        return None


@dataclass
class ParseResult:
    """Structured parser output.

    ``to_dict`` only emits fields that carry meaning so the dict matches the
    pre-refactor return shapes exactly (no spurious ``None``/``False`` keys).
    """

    doc_id: str
    file_path: str
    parse_format: str
    content: str
    blocks_path: str = ""
    parse_engine: str | None = None
    parse_stage_skipped: bool = False
    parse_warnings: dict[str, Any] | None = None
    # LLM cache keys minted during the parse stage (docx smart_heading).
    # Fixed, first-class field: the pipeline mirrors it into
    # doc_status.metadata so adelete_by_doc_id(delete_llm_cache=True) can
    # purge parse-stage cache — there is no chunk llm_cache_list at parse
    # time to carry them.
    smartheading_llm_cache_ids: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "doc_id": self.doc_id,
            "file_path": self.file_path,
            "parse_format": self.parse_format,
            "content": self.content,
            "blocks_path": self.blocks_path,
        }
        if self.parse_engine is not None:
            out["parse_engine"] = self.parse_engine
        if self.parse_stage_skipped:
            out["parse_stage_skipped"] = True
        if self.parse_warnings:
            out["parse_warnings"] = self.parse_warnings
        if self.smartheading_llm_cache_ids:
            out["smartheading_llm_cache_ids"] = self.smartheading_llm_cache_ids
        return out


class BaseParser(ABC):
    """Abstract base for every parser engine.

    Subclasses set ``engine_name`` and implement :meth:`parse`.  Capability
    metadata (suffixes/queue group/endpoint) is declared in the registry
    ``ParserSpec``, not here.
    """

    engine_name: str

    @abstractmethod
    async def parse(self, ctx: ParseContext) -> ParseResult:
        """Parse one document and return its :class:`ParseResult`."""
        ...
