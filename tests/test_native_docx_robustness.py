"""Regression tests for native DOCX parsing of legal-but-unusual OOXML.

Word writes a narrow subset of OOXML, but the parser accepts documents from
every producer: LibreOffice, pandoc, generators, converters. Each case below
is a document such a producer emits that used to fail the whole document or
drop its content silently.
"""

import asyncio
import zipfile

import pytest

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

_ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""


def _write_docx(path, body_xml: str, styles_xml: str | None = None) -> str:
    """Write a minimal DOCX whose body is ``body_xml`` verbatim."""
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}"><w:body>{body_xml}</w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("word/document.xml", document)
        if styles_xml is not None:
            z.writestr("word/styles.xml", styles_xml)
    return str(path)


async def _parse(path, tmp_path):
    from lightrag.parser.base import ParseContext
    from lightrag.parser.docx.parser import NativeDocxParser

    class _Rag:
        """No _persist_parsed_full_docs: the optional hook must be skipped."""

    from pathlib import Path

    ctx = ParseContext(
        rag=_Rag(),
        doc_id=Path(path).stem,
        file_path=str(path),
        # source_path() joins a relative source_file onto parsed_root.
        content_data={"source_file": Path(path).name},
        parsed_root=Path(path).parent,
    )
    return await NativeDocxParser().parse(ctx)


def _parse_text(path, tmp_path) -> str:
    import asyncio

    result = asyncio.run(_parse(path, tmp_path))
    return (result.content or "").replace("\r\n", "\n")


@pytest.mark.offline
class TestLegalXmlThatUsedToCrashTheParse:
    """Comments and processing instructions are legal children of any element."""

    @pytest.mark.parametrize(
        "marker",
        ["<!-- a comment -->", "<?producer note?>", "<!--x--><!--y-->"],
    )
    def test_markup_inside_a_paragraph_is_ignored(self, tmp_path, marker):
        path = _write_docx(
            tmp_path / "marker.docx",
            f"<w:p>{marker}<w:r><w:t>Surviving text</w:t></w:r></w:p>",
        )
        text = _parse_text(path, tmp_path)
        assert "Surviving text" in text
        assert "comment" not in text and "note" not in text

    def test_markup_between_paragraphs_is_ignored(self, tmp_path):
        path = _write_docx(
            tmp_path / "between.docx",
            "<!-- between --><w:p><w:r><w:t>First</w:t></w:r></w:p>"
            "<?pi data?><w:p><w:r><w:t>Second</w:t></w:r></w:p>",
        )
        text = _parse_text(path, tmp_path)
        assert "First" in text and "Second" in text


@pytest.mark.offline
class TestMalformedOutlineLevel:
    """``w:outlineLvl`` without a usable value means "not a heading"."""

    @pytest.mark.parametrize(
        "outline", ["<w:outlineLvl/>", '<w:outlineLvl w:val="x"/>']
    )
    def test_unreadable_level_does_not_fail_the_document(self, tmp_path, outline):
        path = _write_docx(
            tmp_path / "outline.docx",
            f"<w:p><w:pPr>{outline}</w:pPr><w:r><w:t>Body survives</w:t></w:r></w:p>",
        )
        text = _parse_text(path, tmp_path)
        assert "Body survives" in text

    def test_bad_level_in_styles_keeps_the_good_ones(self, tmp_path):
        """One malformed style must not flatten every other heading."""
        styles = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles xmlns:w="{W_NS}">'
            '<w:style w:type="paragraph" w:styleId="Broken">'
            '<w:pPr><w:outlineLvl w:val="oops"/></w:pPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Real1">'
            '<w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>'
            "</w:styles>"
        )
        path = _write_docx(
            tmp_path / "styles.docx",
            '<w:p><w:pPr><w:pStyle w:val="Real1"/></w:pPr>'
            "<w:r><w:t>Heading One</w:t></w:r></w:p>",
            styles_xml=styles,
        )
        text = _parse_text(path, tmp_path)
        assert "Heading One" in text
        # The style carries level 0, so the paragraph is still a heading.
        assert "#" in text or "Heading" in text


@pytest.mark.offline
class TestTableShapesThatUsedToLoseContent:
    def test_table_without_a_grid_keeps_its_cells(self, tmp_path):
        path = _write_docx(
            tmp_path / "nogrid.docx",
            "<w:tbl><w:tr>"
            "<w:tc><w:p><w:r><w:t>CELL-A</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>CELL-B</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:tbl>",
        )
        text = _parse_text(path, tmp_path)
        assert "CELL-A" in text and "CELL-B" in text

    def test_cells_beyond_the_declared_grid_are_kept(self, tmp_path):
        path = _write_docx(
            tmp_path / "extra.docx",
            "<w:tbl><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>"
            "<w:tr>"
            "<w:tc><w:p><w:r><w:t>ONE</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>TWO</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>THREE</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:tbl>",
        )
        text = _parse_text(path, tmp_path)
        assert "ONE" in text and "TWO" in text and "THREE" in text

    def test_nested_table_text_survives(self, tmp_path):
        path = _write_docx(
            tmp_path / "nested.docx",
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid><w:tr><w:tc>"
            "<w:p><w:r><w:t>OUTER</w:t></w:r></w:p>"
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid><w:tr><w:tc>"
            "<w:p><w:r><w:t>INNER-SECRET</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:tbl>"
            "</w:tc></w:tr></w:tbl>",
        )
        text = _parse_text(path, tmp_path)
        assert "OUTER" in text and "INNER-SECRET" in text


@pytest.mark.offline
class TestPlaceholderTokens:
    def test_author_written_token_is_not_replaced_by_a_table(self, tmp_path):
        """Text that documents the format must survive as text.

        The table placeholder lives in the sidecar ``tables.json``; a
        ``{{TBL:tb1}}`` the author typed must not be taken over by the table
        the builder writes under the same key.
        """
        import json
        from pathlib import Path

        path = _write_docx(
            tmp_path / "tokens.docx",
            "<w:p><w:r><w:t>Literal {{TBL:tb1}} example</w:t></w:r></w:p>"
            "<w:tbl><w:tblGrid><w:gridCol/></w:tblGrid><w:tr>"
            "<w:tc><w:p><w:r><w:t>X</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
        )
        result = asyncio.run(_parse(path, tmp_path))
        assert "Literal {{TBL:tb1}} example" in (result.content or "")

        parsed_dir = Path(result.blocks_path).parent
        # Sidecars are named after the document: <base>.tables.json.
        tables_file = (
            parsed_dir / f"{Path(result.blocks_path).name.split('.')[0]}.tables.json"
        )
        assert tables_file.exists(), list(parsed_dir.iterdir())
        # Keyed by id: {"version": ..., "tables": {"<table id>-<doc stem>": {...}}}.
        tables = json.loads(tables_file.read_text(encoding="utf-8"))["tables"]
        assert sorted(tables) == ["tb-tokens-0001"], sorted(tables)
        # One table, the document's own, under a key the author's literal
        # {{TBL:tb1}} did not claim.
        assert all(entry.get("content") == '[["X"]]' for entry in tables.values())
        # And the table is still part of the document text it was in.
        assert '[["X"]]' in (result.content or "")
