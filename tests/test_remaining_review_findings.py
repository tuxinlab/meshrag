"""Regression tests for the remaining review findings.

Each case reproduced a defect that survived the earlier batches: a guard that
was never enforced on one path, a value that was parsed from the wrong form,
and a security default that the audit compared against the wrong string.
"""

import asyncio
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import pytest

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = (
    f'xmlns:w="{W_NS}" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
)

_CT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
_DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
</Relationships>"""

_DRAWING = (
    '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
    '<wp:extent cx="952500" cy="952500"/><wp:docPr id="1" name="Picture 1"/>'
    '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
    '<pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="image1.png"/><pic:cNvPicPr/></pic:nvPicPr>'
    '<pic:blipFill><a:blip r:embed="rId9"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
    '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="952500" cy="952500"/></a:xfrm>'
    '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
    "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
)


def _png(width: int = 8, height: int = 8) -> bytes:
    raw = b"".join(
        b"\x00" + bytes([(x * 30) % 256, 100, 200] * width) for x in range(height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _write_docx(path: Path, body_xml: str) -> Path:
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f"<w:document {NS}><w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", _DOC_RELS)
        z.writestr("word/media/image1.png", _png())
    return path


async def _parse(path: Path, root: Path):
    from lightrag.parser.base import ParseContext
    from lightrag.parser.docx.parser import NativeDocxParser

    ctx = ParseContext(
        rag=None,
        doc_id=path.stem,
        file_path=str(path),
        content_data={"source_file": path.name},
        parsed_root=root,
    )
    return await NativeDocxParser().parse(ctx)


@pytest.mark.offline
class TestZipBombGuardOnTheUploadPath:
    """The API's pre-enqueue DOCX read must go through the budget guard.

    ``NativeDocxParser`` and the legacy engine both refuse an oversized
    declared expansion, but ``_extract_docx`` (used by the dedup precheck and
    the default extraction branch) handed the raw bytes straight to
    python-docx, so a small upload declaring gigabytes was inflated.
    """

    def test_extract_docx_refuses_a_declared_bomb(self):
        from lightrag.api.routers.document_routes import _extract_docx
        from lightrag.parser.docx.zip_budget import DocxDecompressionBudgetError

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr(
                "word/document.xml",
                b"<w:document>" + b"A" * (200 * 1024 * 1024) + b"</w:document>",
            )
        with pytest.raises(DocxDecompressionBudgetError):
            _extract_docx(buf.getvalue())

    def test_extract_docx_still_reads_an_ordinary_file(self):
        from lightrag.api.routers.document_routes import _extract_docx

        buf = io.BytesIO()
        body = "<w:p><w:r><w:t>ordinary text</w:t></w:r></w:p>"
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("[Content_Types].xml", _CT)
            z.writestr("_rels/.rels", _RELS)
            z.writestr(
                "word/document.xml",
                f'<?xml version="1.0" encoding="UTF-8"?><w:document {NS}><w:body>{body}</w:body></w:document>',
            )
        assert "ordinary text" in _extract_docx(buf.getvalue())


@pytest.mark.offline
class TestDrawingInsideATableCell:
    """A picture in a table cell must reach ``drawings.json``.

    The rewrite passes run table-then-drawing, and a table becomes a single
    ``{{TBL:k}}`` placeholder before the drawing pass looks at its text. The
    cell's ``<drawing>`` therefore stayed a raw tag: the asset was on disk but
    no sidecar entry existed, so image analysis never saw it.
    """

    def test_cell_drawing_reaches_the_sidecar(self, tmp_path):
        from lightrag.image_analysis import load_drawings

        body = (
            "<w:p><w:r><w:t>Before.</w:t></w:r></w:p>"
            "<w:tbl><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>"
            f"<w:tr><w:tc><w:p><w:r><w:t>cell</w:t></w:r></w:p><w:p>{_DRAWING}</w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>other</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>After.</w:t></w:r></w:p>"
        )
        path = _write_docx(tmp_path / "cellimg.docx", body)
        result = asyncio.run(_parse(path, tmp_path))

        parsed = Path(result.blocks_path).parent
        drawings_file = parsed / "cellimg.drawings.json"
        assert drawings_file.exists(), sorted(p.name for p in parsed.iterdir())
        entries = json.loads(drawings_file.read_text(encoding="utf-8"))["drawings"]
        assert len(entries) == 1, entries
        entry = next(iter(entries.values()))
        assert entry["format"] == "png"
        assert entry["path"], "the asset path was dropped"
        assert (parsed / entry["path"]).exists(), entry["path"]
        # And the loader the image analysis uses finds it.
        assert list(load_drawings(parsed)), "image analysis would see nothing"

    def test_the_cell_text_names_the_drawing(self, tmp_path):
        body = (
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid>"
            f"<w:tr><w:tc><w:p>{_DRAWING}</w:p></w:tc></w:tr></w:tbl>"
        )
        path = _write_docx(tmp_path / "named.docx", body)
        result = asyncio.run(_parse(path, tmp_path))
        text = result.content or ""
        assert "<drawing " in text
        # Inside a JSON table body the attributes arrive JSON-escaped
        # (``format=\"png\"``); decode the body and check the real values.
        import re

        tag_match = re.search(r"(<table[^>]*>)(.*?)(</table>)", text, re.DOTALL)
        assert tag_match, text[:200]
        rows = json.loads(tag_match.group(2))
        cell = rows[0][0]
        assert "<drawing " in cell
        assert 'format="png"' in cell
        assert 'path="' in cell


@pytest.mark.offline
class TestTextEncodingRefusesBoMLessUTF16:
    """UTF-16 without a BOM must be reported, not decoded as UTF-8 with NULs.

    Those bytes are usually valid UTF-8, so the old decode "succeeded" and the
    parser saw text whose every other character was a NUL -- no headings, no
    structure, silently.
    """

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be", "utf-32-le"])
    def test_refused(self, codec):
        from lightrag.parser.text_decoding import TextDecodeError, decode_text_bytes

        with pytest.raises(TextDecodeError) as exc:
            decode_text_bytes("Hello world".encode(codec))
        assert "NUL" in str(exc.value) or "byte order mark" in str(exc.value)

    @pytest.mark.parametrize("codec", ["utf-8", "utf-16", "utf-32"])
    def test_supported_encodings_still_work(self, codec):
        from lightrag.parser.text_decoding import decode_text_bytes

        assert decode_text_bytes("Chinese 中文 ok".encode(codec)) == "Chinese 中文 ok"


@pytest.mark.offline
class TestNestedHtmlTableCloseTag:
    """An HTML body may nest a table; the outer one must reach its own close."""

    def test_find_table_close_counts_depth(self):
        from lightrag.table_markup import find_table_close

        nested = (
            '<table id="t" format="html"><tr><td>OUTER'
            "<table><tr><td>INNER</td></tr></table>"
            "AFTER</td></tr></table>"
        )
        close = find_table_close(nested, nested.index(">") + 1)
        assert close is not None
        body = nested[nested.index(">") + 1 : close]
        assert "AFTER" in body, "the outer table's remaining rows were cut off"
        assert nested[close:].startswith("</table>")

    def test_flat_table_unchanged(self):
        from lightrag.table_markup import find_table_close

        flat = "<table><tr><td>ONLY</td></tr></table>"
        close = find_table_close(flat, flat.index(">") + 1)
        assert flat[close:] == "</table>"


@pytest.mark.offline
class TestAssetFilenamesArePortable:
    """A ZIP member may carry characters Windows cannot store."""

    @pytest.mark.parametrize(
        "suggested", ["a?b.png", "a*b.png", "x|y<z>.png", "a:b.png", 'a"b.png']
    )
    def test_windows_invalid_characters_are_replaced(self, suggested):
        from lightrag.sidecar.writer import safe_asset_filename

        result = safe_asset_filename(suggested)
        assert not any(c in result for c in '<>:"|?*'), result
        assert result.endswith(".png")

    def test_long_names_are_bounded_with_the_extension_kept(self):
        from lightrag.sidecar.writer import safe_asset_filename

        result = safe_asset_filename("n" * 400 + ".png")
        assert len(result) <= 150, len(result)
        assert result.endswith(".png")

    def test_ordinary_names_are_untouched(self):
        from lightrag.sidecar.writer import safe_asset_filename

        assert safe_asset_filename("image1.png") == "image1.png"


@pytest.mark.offline
class TestTableDrawingSurvivesChunking:
    """A picture inside a table must keep its tag and description together.

    The chunker splits an oversized table by rows and falls back to a character
    split when it cannot. A character split put a truncated ``<drawing …`` in
    one chunk and the ``[Image: …]`` description in the next, so the image lost
    its owner -- exactly the failure the paragraph-level atomic rule fixes for
    prose, but tables take the table path.
    """

    def _chunks(self, blocks_path, *, chunk_size=120):
        from lightrag.chunker.paragraph_semantic import (
            chunking_by_paragraph_semantic,
        )
        from lightrag.utils import Tokenizer

        class _Tok:
            def encode(self, content):
                return [ord(c) for c in content]

            def decode(self, tokens):
                return "".join(chr(t) for t in tokens)

        return chunking_by_paragraph_semantic(
            Tokenizer("t", _Tok()),
            "x",
            chunk_size,
            blocks_path=str(blocks_path),
            chunk_overlap_token_size=0,
        )

    def test_tag_and_description_are_in_one_chunk(self, tmp_path):
        body = (
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid>"
            f"<w:tr><w:tc><w:p>{_DRAWING}</w:p></w:tc></w:tr></w:tbl>"
        )
        path = _write_docx(tmp_path / "tblchunk.docx", body)
        result = asyncio.run(_parse(path, tmp_path))
        blocks_path = Path(result.blocks_path)

        # What image analysis does after a parse: append the description.
        text = blocks_path.read_text(encoding="utf-8")
        text = text.replace(
            "/>", "/> [Image: a test description that is long enough to matter]"
        )
        blocks_path.write_text(text, encoding="utf-8")

        chunks = self._chunks(blocks_path)
        holders = [c for c in chunks if "<drawing" in c["content"]]
        assert holders, "the drawing disappeared from the chunks"
        for chunk in holders:
            body_text = chunk["content"]
            if "[Image:" not in body_text:
                continue
            # The description that was appended must be closed here, not cut.
            assert "]" in body_text.split("[Image:", 1)[1], body_text[:200]


@pytest.mark.offline
class TestTableWithCellDrawingStaysValidJson:
    """Expanding a cell drawing must not break the table's JSON body.

    The first attempt pasted the rendered ``<drawing id="…">`` into the
    already-encoded body. Its quotes are not JSON-escaped, so the body stopped
    parsing: ``parse_table_tag`` returned None and the chunker silently fell
    back to a character split for every such table. The rows are re-serialized
    with the expanded cell text instead, so the tag arrives escaped.
    """

    def test_body_parses_and_carries_the_drawing(self, tmp_path):
        from lightrag.table_markup import parse_table_tag

        body = (
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid>"
            f"<w:tr><w:tc><w:p>{_DRAWING}</w:p></w:tc></w:tr></w:tbl>"
        )
        path = _write_docx(tmp_path / "jsonok.docx", body)
        result = asyncio.run(_parse(path, tmp_path))

        rows = [
            json.loads(line)
            for line in Path(result.blocks_path)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        content = next(r for r in rows if r.get("type") == "content")["content"]

        import re

        tag_match = re.search(r"(<table[^>]*>)(.*?)(</table>)", content, re.DOTALL)
        assert tag_match, content[:200]

        # The body must be valid JSON again.
        decoded = json.loads(tag_match.group(2))
        assert isinstance(decoded, list)
        cell = decoded[0][0]
        assert "<drawing " in cell
        assert 'format="png"' in cell
        assert 'path="' in cell

        # And the shared reader agrees.
        parsed = parse_table_tag(tag_match.group(0))
        assert parsed is not None, "parse_table_tag rejected the rendered table"
        assert "<drawing " in parsed[1][0][0]


@pytest.mark.offline
class TestDescriptionInjectionIntoATableCell:
    """The VLM description must reach a drawing that lives in table JSON.

    ``inject_image_descriptions`` looked for the plain ``<drawing id="…"``
    spelling. A drawing inside a JSON table body carries escaped quotes
    (``<drawing id=\\"…\\"``), so the tag was never found and a picture in a
    cell was parsed, exported and analysed but its description stayed out of
    the document.
    """

    def test_plain_and_escaped_tags_both_get_the_description(self):
        from lightrag.image_analysis import inject_image_descriptions

        plain = 'x <drawing id="im-1" format="png" /> y'
        out_plain = inject_image_descriptions(plain, {"im-1": "DESC"})
        assert "[Image: DESC]" in out_plain
        assert out_plain.index("[Image: DESC]") > out_plain.index("/>")

        # Inside a JSON body every quote of the tag is backslash-escaped.
        escaped = json.dumps([['x <drawing id="im-1" format="png" /> y']])
        assert '\\"' in escaped, escaped
        out_escaped = inject_image_descriptions(escaped, {"im-1": "DESC"})
        assert "[Image: DESC]" in out_escaped
        # Still valid JSON: the description carries no quotes of its own here.
        assert isinstance(json.loads(out_escaped), list)

    def test_an_unknown_key_is_left_alone(self):
        from lightrag.image_analysis import inject_image_descriptions

        text = 'x <drawing id="im-other" format="png" /> y'
        assert inject_image_descriptions(text, {"im-1": "DESC"}) == text
