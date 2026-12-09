"""Analyse images found by the parser and fold the descriptions into chunk text.

Paragraph-semantic chunking leaves ``{{IMG:key}}`` placeholders in the block
text; without this step an image contributes nothing but its placeholder, so a
document whose meaning lives in its diagrams indexes as if they were blank.

Design notes
------------
* **Opt-in.** Analysis costs a vision-model call per image, so it runs only when
  ``VLM_PROCESS_ENABLE`` is set AND the ``vlm`` role resolves to a callable.
* **Best effort.** A failed or disabled analysis leaves the placeholder intact
  and logs; it must never fail the document.
* **Bounded.** Per-image byte and pixel limits are enforced before any call, so
  a pathological file cannot exhaust memory or the model's context.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from lightrag.utils import get_env_value, logger

# Ceiling on a single image handed to the VLM. Base64 inflates by ~4/3, so this
# also bounds the request body a vision endpoint receives.
DEFAULT_VLM_MAX_IMAGE_BYTES = 5 * 1024 * 1024
# Below this a diagram has no legible content; above it, tiling would be needed.
DEFAULT_VLM_MIN_IMAGE_PIXEL = 64

IMAGE_SUMMARY_PROMPT = """Describe this image for a knowledge base index.

Focus on what it conveys, not on its visual style:
- If it is a diagram or chart: name the components and the relationships or flows between them.
- If it is a table: state the columns and the notable values.
- If it is a screenshot: describe the interface and any visible labels.
- If it contains text: transcribe the key text verbatim.

Answer in {language} with 2-4 sentences. Do not speculate about anything not visible."""


def _vlm_max_bytes() -> int:
    return int(get_env_value("VLM_MAX_IMAGE_BYTES", DEFAULT_VLM_MAX_IMAGE_BYTES, int))


def _vlm_min_pixel() -> int:
    return int(get_env_value("VLM_MIN_IMAGE_PIXEL", DEFAULT_VLM_MIN_IMAGE_PIXEL, int))


def load_drawings(sidecar_dir: Path) -> dict[str, dict[str, Any]]:
    """Read ``*.drawings.json`` beside the blocks sidecar, or an empty map."""
    candidates = sorted(Path(sidecar_dir).glob("*.drawings.json"))
    if not candidates:
        return {}
    try:
        payload = json.loads(candidates[0].read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Could not read {candidates[0].name}: {e}")
        return {}
    drawings = payload.get("drawings") if isinstance(payload, dict) else None
    return drawings if isinstance(drawings, dict) else {}


def _select_images(
    sidecar_dir: Path, drawings: dict[str, dict[str, Any]]
) -> list[tuple[str, str, str]]:
    """Pick analysable images as ``(placeholder_key, base64, mime)``.

    Skips anything too small to carry meaning and anything over the size
    ceiling, logging the reason so a missing description is explainable.
    """
    from lightrag.llm._vision_utils import read_image_dimensions

    max_bytes = _vlm_max_bytes()
    min_pixel = _vlm_min_pixel()
    selected: list[tuple[str, str, str]] = []

    for key, entry in drawings.items():
        rel = entry.get("path")
        if not rel:
            continue
        path = Path(sidecar_dir) / rel
        if not path.exists():
            logger.debug(f"Drawing {key}: asset missing at {path}")
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > max_bytes:
            logger.info(
                f"Drawing {key}: {size} bytes exceeds VLM_MAX_IMAGE_BYTES "
                f"({max_bytes}); not analysed"
            )
            continue

        dims = read_image_dimensions(path)
        if dims and (dims[0] < min_pixel or dims[1] < min_pixel):
            logger.debug(
                f"Drawing {key}: {dims[0]}x{dims[1]} below "
                f"VLM_MIN_IMAGE_PIXEL ({min_pixel}); not analysed"
            )
            continue

        mime = entry.get("format") or "png"
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        selected.append((key, base64.b64encode(raw).decode(), f"image/{mime}"))
    return selected


async def analyze_images(
    *,
    sidecar_dir: Path,
    global_config: dict,
    language: str = "English",
) -> dict[str, str]:
    """Describe each analysable image; returns ``{placeholder_key: description}``.

    Returns an empty map when analysis is disabled, the ``vlm`` role is not
    configured, or no image qualifies — callers then leave the text untouched.
    """
    if not get_env_value("VLM_PROCESS_ENABLE", False, bool):
        return {}

    role_funcs = global_config.get("role_llm_funcs") or {}
    vlm_func = role_funcs.get("vlm")
    if vlm_func is None:
        logger.info(
            "VLM_PROCESS_ENABLE is set but no vlm role is configured; "
            "images will not be analysed"
        )
        return {}

    drawings = load_drawings(sidecar_dir)
    if not drawings:
        return {}

    selected = _select_images(Path(sidecar_dir), drawings)
    if not selected:
        return {}

    prompt = IMAGE_SUMMARY_PROMPT.format(language=language)
    results: dict[str, str] = {}
    for key, b64, mime in selected:
        try:
            description = await vlm_func(
                prompt,
                image_inputs=[{"base64": b64, "mime_type": mime}],
            )
        except Exception as e:
            logger.warning(f"Drawing {key}: VLM analysis failed: {e}")
            continue
        text = (description or "").strip()
        if text:
            results[key] = text
            logger.debug(f"Drawing {key}: {len(text)} chars of description")
    if results:
        logger.info(
            f"Analysed {len(results)}/{len(selected)} images in {sidecar_dir.name}"
        )
    return results


def inject_image_descriptions(text: str, descriptions: dict[str, str]) -> str:
    """Attach each image description to the block that references it.

    Two placeholders exist and both must be handled:

    * ``<drawing id="im-..." ... />`` — what the sidecar writer emits into block
      content for native documents. This is the one real documents contain.
    * ``{{IMG:key}}`` — the writer's internal template marker, still present in
      text that did not go through placeholder expansion.

    The drawing tag is kept and the description appended after it, rather than
    replaced: the tag carries the asset path and format, which is useful for
    tracing, and dropping it would silently rewrite the parsed structure.
    """
    if not descriptions or not text:
        return text

    for key, description in descriptions.items():
        # A drawing inside a JSON table body has its quotes escaped
        # (``<drawing id=\"im-1\"``), so the plain form never matches there and
        # a picture in a table cell stayed undescribed. Try both spellings.
        for tag in (f'<drawing id="{key}"', f'<drawing id=\\"{key}\\\"'):
            idx = text.find(tag)
            while idx != -1:
                close = text.find("/>", idx)
                if close == -1:
                    break
                close += 2
                text = f"{text[:close]} [Image: {description}]{text[close:]}"
                idx = text.find(tag, close + len(description))
        text = text.replace(f"{{{{IMG:{key}}}}}", f"[Image: {description}]")
    return text


def inject_into_sidecar(blocks_path: Path, descriptions: dict[str, str]) -> int:
    """Append image descriptions into ``blocks.jsonl`` content rows.

    Paragraph-semantic chunking reads the SIDECAR, not the caller's text: it
    re-derives every block from ``blocks.jsonl`` so it can honour headings. An
    injection into the in-memory text is therefore discarded, which is exactly
    what happened before this existed — the model was called, the description
    was produced, and the chunk never saw it.

    The drawing tag is kept and the description appended after it, so the asset
    path stays traceable.

    Returns the number of blocks changed (0 when nothing matched).
    """
    if not descriptions or not blocks_path or not Path(blocks_path).exists():
        return 0

    path = Path(blocks_path)
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except Exception as e:
        logger.warning(f"Could not read {path.name} for image injection: {e}")
        return 0

    changed = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("type") != "content":
            continue
        body = row.get("content")
        if not isinstance(body, str):
            continue
        updated = inject_image_descriptions(body, descriptions)
        if updated != body:
            row["content"] = updated
            changed += 1

    if changed:
        try:
            path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            logger.info(f"Injected image descriptions into {changed} block(s)")
        except Exception as e:
            logger.warning(f"Could not write image descriptions to {path.name}: {e}")
            return 0
    return changed
