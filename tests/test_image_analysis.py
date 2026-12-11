"""Regression tests for image analysis (the VLM role's first consumer).

Before this, the ``vlm`` role was registered and configurable but nothing called
it, and parser output kept ``{{IMG:key}}`` placeholders verbatim — so a document
whose meaning lived in its diagrams indexed as if the diagrams were blank.
"""

import json
import struct
import zlib
from pathlib import Path

import pytest


def _png(width=8, height=8):
    """A minimal valid PNG of the requested size."""

    def chunk(tag, data):
        payload = tag + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x00" * (width * 3 + 1) * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _sidecar(tmp_path: Path, drawings: dict, assets: dict[str, bytes] | None = None):
    side = tmp_path / "doc.parsed"
    assets_dir = side / "doc.blocks.assets"
    assets_dir.mkdir(parents=True)
    for name, data in (assets or {}).items():
        (assets_dir / name).write_bytes(data)
    (side / "doc.drawings.json").write_text(
        json.dumps({"version": "1.0", "drawings": drawings}), encoding="utf-8"
    )
    return side


@pytest.mark.offline
class TestImageAnalysis:
    def test_disabled_by_default(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import analyze_images

        monkeypatch.delenv("VLM_PROCESS_ENABLE", raising=False)
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png()},
        )
        called = []

        async def vlm(prompt, image_inputs=None, **kw):
            called.append(1)
            return "x"

        result = asyncio_run(
            analyze_images(
                sidecar_dir=side,
                global_config={"role_llm_funcs": {"vlm": vlm}},
            )
        )
        assert result == {}
        assert called == [], "VLM must not be called when disabled"

    def test_enabled_analyses_and_injects(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import (
            analyze_images,
            inject_image_descriptions,
        )

        monkeypatch.setenv("VLM_PROCESS_ENABLE", "true")
        monkeypatch.setenv("VLM_MIN_IMAGE_PIXEL", "1")
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png()},
        )

        async def vlm(prompt, image_inputs=None, **kw):
            assert image_inputs and image_inputs[0]["mime_type"] == "image/png"
            return "三层架构图。"

        result = asyncio_run(
            analyze_images(
                sidecar_dir=side,
                global_config={"role_llm_funcs": {"vlm": vlm}},
            )
        )
        assert result == {"im-1": "三层架构图。"}
        assert (
            inject_image_descriptions("a {{IMG:im-1}} b", result)
            == "a [Image: 三层架构图。] b"
        )

    def test_missing_vlm_role_is_a_noop(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import analyze_images

        monkeypatch.setenv("VLM_PROCESS_ENABLE", "true")
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png()},
        )
        # Enabled but no role configured: must not raise, just do nothing.
        assert asyncio_run(analyze_images(sidecar_dir=side, global_config={})) == {}

    def test_oversized_image_is_skipped(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import analyze_images

        monkeypatch.setenv("VLM_PROCESS_ENABLE", "true")
        monkeypatch.setenv("VLM_MAX_IMAGE_BYTES", "10")
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png()},
        )
        called = []

        async def vlm(prompt, image_inputs=None, **kw):
            called.append(1)
            return "x"

        result = asyncio_run(
            analyze_images(
                sidecar_dir=side, global_config={"role_llm_funcs": {"vlm": vlm}}
            )
        )
        assert result == {}
        assert called == [], "an oversized image must not reach the model"

    def test_tiny_image_is_skipped(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import analyze_images

        monkeypatch.setenv("VLM_PROCESS_ENABLE", "true")
        monkeypatch.setenv("VLM_MIN_IMAGE_PIXEL", "64")
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png(4, 4)},
        )
        called = []

        async def vlm(prompt, image_inputs=None, **kw):
            called.append(1)
            return "x"

        result = asyncio_run(
            analyze_images(
                sidecar_dir=side, global_config={"role_llm_funcs": {"vlm": vlm}}
            )
        )
        assert result == {}
        assert called == []

    def test_vlm_failure_does_not_raise(self, tmp_path, monkeypatch):
        from lightrag.image_analysis import analyze_images

        monkeypatch.setenv("VLM_PROCESS_ENABLE", "true")
        monkeypatch.setenv("VLM_MIN_IMAGE_PIXEL", "1")
        side = _sidecar(
            tmp_path,
            {"im-1": {"path": "doc.blocks.assets/a.png", "format": "png"}},
            {"a.png": _png()},
        )

        async def vlm(prompt, image_inputs=None, **kw):
            raise RuntimeError("vision endpoint down")

        # A broken vision model must never fail the document.
        assert (
            asyncio_run(
                analyze_images(
                    sidecar_dir=side, global_config={"role_llm_funcs": {"vlm": vlm}}
                )
            )
            == {}
        )

    def test_placeholder_without_description_survives(self):
        # Keeping the placeholder makes the omission auditable.
        from lightrag.image_analysis import inject_image_descriptions

        assert inject_image_descriptions("x {{IMG:im-9}} y", {}) == "x {{IMG:im-9}} y"
        assert (
            inject_image_descriptions("x {{IMG:im-9}} y", {"im-1": "d"})
            == "x {{IMG:im-9}} y"
        )

    def test_injects_after_real_drawing_tag(self):
        """The sidecar writer emits ``<drawing id=... />``, not ``{{IMG:}}``.

        This is the form real documents contain; handling only the template
        marker meant the model was called but its description never reached the
        chunk.
        """
        from lightrag.image_analysis import inject_image_descriptions

        text = 'before <drawing id="im-1" format="png" path="a.png" src="" /> after'
        out = inject_image_descriptions(text, {"im-1": "三层架构图。"})
        assert "[Image: 三层架构图。]" in out
        # The tag itself is preserved for traceability.
        assert '<drawing id="im-1"' in out
        # The description lands after the tag, before the following text.
        assert out.index("[Image:") < out.index(" after")

    def test_handles_multiple_drawings(self):
        from lightrag.image_analysis import inject_image_descriptions

        text = (
            '<drawing id="im-1" format="png" path="a.png" src="" />'
            " mid "
            '<drawing id="im-2" format="png" path="b.png" src="" />'
        )
        out = inject_image_descriptions(text, {"im-1": "one", "im-2": "two"})
        assert "[Image: one]" in out and "[Image: two]" in out
        assert out.index("[Image: one]") < out.index("[Image: two]")

    def test_inject_into_sidecar_reaches_the_blocks_file(self, tmp_path):
        """P chunking reads the SIDECAR, so injection must land there.

        Injecting only the in-memory text was discarded at chunk time: the model
        ran, produced a description, and the chunk never contained it.
        """
        from lightrag.image_analysis import inject_into_sidecar

        blocks = tmp_path / "doc.blocks.jsonl"
        rows = [
            {"type": "meta", "version": "1.0"},
            {
                "type": "content",
                "blockid": "b1",
                "content": 'text <drawing id="im-1" path="a.png" src="" /> tail',
            },
            {"type": "content", "blockid": "b2", "content": "no images here"},
        ]
        blocks.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

        changed = inject_into_sidecar(blocks, {"im-1": "架构图"})
        assert changed == 1

        after = [
            json.loads(line)
            for line in blocks.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert "[Image: 架构图]" in after[1]["content"]
        assert after[2]["content"] == "no images here", "unrelated blocks untouched"
        assert after[0]["type"] == "meta", "meta row preserved"

    def test_inject_into_sidecar_no_match(self, tmp_path):
        from lightrag.image_analysis import inject_into_sidecar

        blocks = tmp_path / "d.blocks.jsonl"
        blocks.write_text(
            json.dumps({"type": "content", "content": "plain"}) + "\n", encoding="utf-8"
        )
        assert inject_into_sidecar(blocks, {"im-9": "x"}) == 0

    def test_inject_into_sidecar_missing_file(self, tmp_path):
        from lightrag.image_analysis import inject_into_sidecar

        assert inject_into_sidecar(tmp_path / "nope.jsonl", {"im-1": "x"}) == 0

    def test_load_drawings_tolerates_corrupt_sidecar(self, tmp_path):
        from lightrag.image_analysis import load_drawings

        side = tmp_path / "bad.parsed"
        side.mkdir()
        (side / "bad.drawings.json").write_text("{not json", encoding="utf-8")
        assert load_drawings(side) == {}

    def test_load_drawings_missing_file(self, tmp_path):
        from lightrag.image_analysis import load_drawings

        side = tmp_path / "none.parsed"
        side.mkdir()
        assert load_drawings(side) == {}


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
