"""Native DOCX IR builder: ``extract_docx_blocks`` output → :class:`IRDoc`.

Input contract: a list of block dicts as produced by
``lightrag.parser.docx.parse_document.extract_docx_blocks``. Each
block carries ``content`` text in which ``<table>``, ``<equation>`` and
``<drawing …/>`` placeholders are already embedded by the upstream parser.
The builder rewrites those placeholders into IR placeholder tokens
(``{{TBL:k}} / {{EQ:k}} / {{EQI:k}} / {{IMG:k}}``) and builds the matching
``IRTable`` / ``IREquation`` / ``IRDrawing`` items.

Asset bytes are extracted to disk by the upstream parser *before* this
builder runs (via ``DrawingExtractionContext`` passed to
``extract_docx_blocks``). The builder therefore declares assets with
``AssetSpec.source=None`` — the writer records each entry's size without
copying.

Block-vs-inline equation distinction follows the legacy native rule: an
``<equation>…</equation>`` tag is *block* iff each side is either the
content boundary or a ``\\n`` character. Anything else stays inline,
keeps its tag in block text without an id, and never enters
``equations.json``.

Positions are always emitted as ``IRPosition(type="paraid", range=[start,
end])`` where each side may be ``None`` (legacy / non-Word docx authors
sometimes omit ``w14:paraId``). The writer's ``to_jsonable`` faithfully
preserves the per-side null so consumers can distinguish "start missing"
vs "both missing".
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from lightrag.parser.docx.drawing_image_extractor import (
    DRAWING_TAG_PATTERN,
    _infer_format_from_target,
    parse_drawing_attributes,
)
from lightrag.sidecar.ir import (
    AssetSpec,
    IRBlock,
    IRDoc,
    IRDrawing,
    IREquation,
    IRPosition,
    IRTable,
)


_TABLE_TAG_RE = re.compile(r"<table>(.*?)</table>", re.DOTALL)
_EQUATION_TAG_RE = re.compile(r"<equation>(.*?)</equation>", re.DOTALL)
# ``{{TBL:tb1}}`` / ``{{EQ:eq1}}`` / ``{{IMG:img1}}`` examples are plausible
# in a document that explains the format, so they are reserved before any
# real placeholder is handed out.
_PLACEHOLDER_TOKEN_RE = re.compile(r"\{\{(TBL|EQ|EQI|IMG):([^{}]+)\}\}")


def _normalize_dimension(rows_value: Any) -> tuple[int, int]:
    if not isinstance(rows_value, list):
        return 0, 0
    num_rows = len(rows_value)
    num_cols = max((len(r) for r in rows_value if isinstance(r, list)), default=0)
    return num_rows, num_cols


def _placeholder_keyspace(reserved: set[str] = frozenset()) -> Callable[[str], str]:
    """Return a key generator producing ``{prefix}{N}`` keys (1-indexed).

    ``reserved`` holds tokens the author wrote in the document text itself.
    A table whose body literally reads ``{{TBL:tb1}}`` must keep that text:
    generating the same key for a real table would replace the author's
    words with the table tag. Skipping reserved keys keeps both. (The
    markdown builder reserves these the same way.)
    """
    counter = itertools.count(1)

    def next_key(prefix: str) -> str:
        while True:
            key = f"{prefix}{next(counter)}"
            if key not in reserved:
                return key

    return next_key


def _safe_asset_ref_from_path(path_val: str, asset_prefix: str) -> str | None:
    """Return the path inside ``asset_prefix`` only when it is safe.

    Native DOCX images are pre-extracted into ``<base>.blocks.assets/``.
    Treat a drawing path as local only when the suffix is a clean POSIX
    relative path. Unsafe local-looking paths are dropped instead of being
    registered as assets or preserved as linked references.
    """
    if not asset_prefix or not path_val.startswith(asset_prefix):
        return None

    rel_raw = path_val[len(asset_prefix) :]
    if not rel_raw or "\\" in rel_raw:
        return None

    rel_path = PurePosixPath(rel_raw)
    if rel_path.is_absolute():
        return None
    if any(part == ".." for part in rel_path.parts):
        return None

    rel = rel_path.as_posix()
    if rel in {"", "."}:
        return None
    return rel


class _PlainMatch:
    """The bit of ``re.Match`` ``replace_drawing`` uses, over a fixed string."""

    def __init__(self, text: str) -> None:
        self._text = text

    def group(self, index: int = 0) -> str:
        return self._text


@dataclass
class _BlockBuilder:
    """Per-block scratch state for the three ``re.sub`` rewrite passes.

    Keeping the replacer routines as bound methods (rather than closures
    redefined inside the per-block loop) means they're compiled once at
    class-load and the state they mutate — ``tables`` / ``drawings`` /
    ``equations`` / ``table_position`` — is held explicitly rather than
    captured implicitly from the enclosing frame.
    """

    next_key: Callable[[str], str]
    assets: list[AssetSpec]
    seen_asset_refs: set[str]
    asset_prefix: str
    block_table_headers: list[Any]
    tables: list[IRTable] = field(default_factory=list)
    drawings: list[IRDrawing] = field(default_factory=list)
    equations: list[IREquation] = field(default_factory=list)
    # Position of the *next* ``<table>`` placeholder within this block,
    # used to look up the matching entry in ``block_table_headers``.
    table_position: int = 0

    def _register_table_drawings(self, table_body_raw: str) -> str:
        """Turn ``<drawing …/>`` tags inside a table body into real drawings.

        The three rewrite passes run in a fixed order (table, equation,
        drawing), and a table is replaced by its ``{{TBL:k}}`` placeholder
        BEFORE the drawing pass looks inside it. A picture in a table cell
        therefore stayed a raw ``<drawing>`` tag in the cell text: the asset
        was written to disk by the extractor, but no ``drawings.json`` entry
        existed, so image analysis never saw it and the sidecar said
        ``drawing_file=false`` with an orphan file next to it.

        The tags are rewritten here, in table order, so the drawing pass sees
        only placeholders -- and a table can nest in another cell without
        being confused for the outer one.
        """

        def _replace(match: "re.Match[str]") -> str:
            # The cell text is JSON-encoded, so every quote inside the tag is
            # a backslash-quote. ``parse_drawing_attributes`` expects a real
            # tag, and on the escaped form it returns {} -- which silently
            # dropped the asset path and the format. Unescape before parsing,
            # then the placeholder goes back into the JSON body where the
            # writer's expansion sees it.
            raw_tag = match.group(0)
            plain_tag = raw_tag.replace('\\"', '"')
            placeholder = self.replace_drawing(_PlainMatch(plain_tag))
            return placeholder

        return DRAWING_TAG_PATTERN.sub(_replace, table_body_raw)

    def replace_table(self, match: "re.Match[str]") -> str:
        # Collect the cell drawings first: after this method returns, the whole
        # table (tags included) is a single placeholder.
        table_body_raw = self._register_table_drawings(match.group(1))
        try:
            rows = json.loads(table_body_raw)
            if not isinstance(rows, list):
                rows = None
        except json.JSONDecodeError:
            rows = None

        if rows is not None:
            parsed_rows: list[list[str]] | None = [
                [str(c) for c in r] if isinstance(r, list) else [str(r)] for r in rows
            ]
            html: str | None = None
        else:
            parsed_rows = None
            html = table_body_raw

        num_rows, num_cols = _normalize_dimension(parsed_rows)

        header_pos = self.table_position
        self.table_position += 1
        header_rows = (
            self.block_table_headers[header_pos]
            if header_pos < len(self.block_table_headers)
            else None
        )
        # Treat empty list / explicit None identically: no header
        # entry on the sidecar item.
        table_header = header_rows if header_rows else None

        placeholder = self.next_key("tb")
        self.tables.append(
            IRTable(
                placeholder_key=placeholder,
                rows=parsed_rows,
                html=html,
                num_rows=num_rows,
                num_cols=num_cols,
                caption="",
                footnotes=[],
                table_header=table_header,
                body_override=table_body_raw,
            )
        )
        return f"{{{{TBL:{placeholder}}}}}"

    def replace_equation(self, match: "re.Match[str]") -> str:
        latex = match.group(1)
        source = match.string
        start, end = match.start(), match.end()
        is_block = (start == 0 or source[start - 1] == "\n") and (
            end == len(source) or source[end] == "\n"
        )
        placeholder = self.next_key("eq")
        self.equations.append(
            IREquation(
                placeholder_key=placeholder,
                latex=latex,
                is_block=is_block,
                caption="",
                footnotes=[],
            )
        )
        token = "EQ" if is_block else "EQI"
        return f"{{{{{token}:{placeholder}}}}}"

    def replace_drawing(self, match: "re.Match[str]") -> str:
        attrs = parse_drawing_attributes(match.group(0))
        path_val = attrs.get("path", "") or ""
        src_val = attrs.get("src", "") or ""
        fmt = attrs.get("format", "") or ""
        if not fmt:
            fmt = _infer_format_from_target(path_val or src_val) or ""

        # ``path`` is local-only: when it names a safe file under
        # <base>.blocks.assets/ (already extracted to disk by
        # DrawingExtractionContext) it is registered as
        # AssetSpec(source=None) and the writer resolves the rendered
        # path via asset_paths. Anything else (empty path, unsafe
        # local-looking path) is dropped and renders as ``path=""``.
        # External/linked references never travel through ``path``:
        # the extractor emits them as the ``src`` attribute, which is
        # passed through verbatim as IRDrawing.src (metadata only,
        # never resolved to disk).
        rel_inside_assets = _safe_asset_ref_from_path(path_val, self.asset_prefix)
        if rel_inside_assets is not None:
            asset_ref = rel_inside_assets
            suggested_name = Path(rel_inside_assets).name or rel_inside_assets
            if asset_ref and asset_ref not in self.seen_asset_refs:
                self.assets.append(
                    AssetSpec(
                        ref=asset_ref,
                        suggested_name=suggested_name,
                        source=None,  # already extracted to disk
                    )
                )
                self.seen_asset_refs.add(asset_ref)
        else:
            asset_ref = ""

        placeholder = self.next_key("im")
        self.drawings.append(
            IRDrawing(
                placeholder_key=placeholder,
                asset_ref=asset_ref,
                fmt=fmt,
                caption="",
                footnotes=[],
                src=src_val,
            )
        )
        return f"{{{{IMG:{placeholder}}}}}"


class NativeDocxIRBuilder:
    """Translate ``extract_docx_blocks`` output into an :class:`IRDoc`.

    The builder is stateless — instantiate per call. ``asset_dir_name`` is
    the relative name (without trailing slash) of ``<base>.blocks.assets/``
    that the upstream parser used when emitting ``<drawing path>``
    attributes; the builder strips that prefix when building
    :attr:`AssetSpec.ref` so the writer's ref↔filename mapping has
    predictable keys.
    """

    def normalize(
        self,
        blocks: list[dict[str, Any]],
        *,
        document_name: str,
        asset_dir_name: str,
        parse_metadata: dict[str, Any] | None = None,
    ) -> IRDoc:
        # Tokens the author wrote in the body are not ours to allocate.
        reserved = {
            match.group(2)
            for block in blocks
            for match in _PLACEHOLDER_TOKEN_RE.finditer(block.get("content") or "")
        }
        next_key = _placeholder_keyspace(reserved)
        ir_blocks: list[IRBlock] = []
        assets: list[AssetSpec] = []
        seen_asset_refs: set[str] = set()

        asset_prefix = f"{asset_dir_name}/" if asset_dir_name else ""

        for block in blocks:
            raw_content = block.get("content") or ""
            heading = block.get("heading") or ""
            level = int(block.get("level", 0) or 0)
            parent_headings = list(block.get("parent_headings") or [])
            # Preserve per-side nulls in [start, end].
            uuid_start = block.get("uuid") or None
            uuid_end = block.get("uuid_end") or None

            builder = _BlockBuilder(
                next_key=next_key,
                assets=assets,
                seen_asset_refs=seen_asset_refs,
                asset_prefix=asset_prefix,
                block_table_headers=list(block.get("table_headers") or []),
            )

            # Rewrite order matches the legacy native flow: tables, then
            # equations, then drawings — each ``re.sub`` operates on the
            # output of the previous pass.
            content_template = _TABLE_TAG_RE.sub(builder.replace_table, raw_content)
            content_template = _EQUATION_TAG_RE.sub(
                builder.replace_equation, content_template
            )
            content_template = DRAWING_TAG_PATTERN.sub(
                builder.replace_drawing, content_template
            )

            positions = [
                IRPosition(type="paraid", range=[uuid_start, uuid_end]),
            ]

            ir_blocks.append(
                IRBlock(
                    content_template=content_template,
                    heading=heading,
                    level=level,
                    parent_headings=parent_headings,
                    is_title_block=bool(block.get("is_title_block")),
                    session_type=block.get("session_type") or "body",
                    positions=positions,
                    tables=builder.tables,
                    drawings=builder.drawings,
                    equations=builder.equations,
                )
            )

        # doc_title: an explicit parse_metadata["doc_title"] wins outright —
        # the smart assembler writes it as its title-block verdict, and an
        # EMPTY string is a real answer ("no title block identified"), not a
        # missing one. Otherwise the legacy chain: first_heading, else file
        # stem (resolved here so the writer doesn't have to know).
        if isinstance(parse_metadata, dict) and "doc_title" in parse_metadata:
            doc_title = str(parse_metadata["doc_title"])
        else:
            first_heading = ""
            if isinstance(parse_metadata, dict):
                first_heading = str(parse_metadata.get("first_heading") or "")
            doc_title = first_heading or (Path(document_name).stem or document_name)

        return IRDoc(
            document_name=document_name,
            document_format=Path(document_name).suffix.lower().lstrip("."),
            doc_title=doc_title,
            split_option={},
            blocks=ir_blocks,
            assets=assets,
            bbox_attributes=None,
        )


__all__ = ["NativeDocxIRBuilder"]
