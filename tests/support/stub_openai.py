"""Deterministic OpenAI-compatible stub for offline end-to-end verification.

The project's real providers may be unavailable in a given environment (expired
subscription, no local model). Storage, chunking and pipeline behaviour does not
depend on model *quality*, so a deterministic stub verifies it reproducibly.

Serves:
  POST /v1/embeddings        -> bag-of-characters vectors (overlap => similarity)
  POST /v1/chat/completions  -> keyword extraction, entity extraction (JSON or
                                delimiter format), or a canned answer

Run: python tests/support/stub_openai.py [port]
"""

import base64
import hashlib
import json
import os
import re
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EMBED_DIM = 2048
TUPLE = "<|#|>"
COMPLETE = "<|COMPLETE|>"
FUNCTION_CHARS = set("是在由的了于和与及或为被把对从到向以之其该这那个我你他她它")

# Model names seen on chat requests, in call order. Tests assert against this to
# prove role-specific models are actually routed (extract vs query vs keyword).
observed_models: list[str] = []
# One entry per chat request that carried images, holding the image-part count.
observed_image_parts: list[int] = []


def deterministic_vector(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Bag-of-characters embedding: texts sharing characters end up similar."""
    accum = [0.0] * dim
    for ch in text:
        digest = hashlib.sha256(ch.encode()).digest()
        for i in range(0, 32, 4):
            idx = struct.unpack("<I", digest[i : i + 4])[0] % dim
            sign = 1.0 if digest[(i + 1) % 32] & 1 else -1.0
            accum[idx] += sign
    if not any(accum):
        accum[0] = 1.0
    norm = sum(v * v for v in accum) ** 0.5
    return [v / norm for v in accum]


def chinese_entities(text: str, limit: int = 6) -> list[str]:
    """Entity-like Chinese terms: the leading content run of each clause."""
    names: list[str] = []
    for clause in re.split(r"[。，、；：！？\s]+", text):
        clause = clause.strip()
        while clause and clause[0] in FUNCTION_CHARS:
            clause = clause[1:]
        run = []
        for ch in clause:
            if ch in FUNCTION_CHARS or not ("\u4e00" <= ch <= "\u9fff"):
                break
            run.append(ch)
            if len(run) >= 4:
                break
        if len(run) >= 2:
            name = "".join(run)
            if name not in names:
                names.append(name)
        if len(names) >= limit:
            break
    return names


def keywords_payload(prompt: str) -> dict:
    runs = re.findall(r"[\u4e00-\u9fff]{2,}", prompt)
    terms: list[str] = []
    if runs:
        question = runs[-1]
        for candidate in (question, question[:4], question[:3], question[:2]):
            if len(candidate) >= 2 and candidate not in terms:
                terms.append(candidate)
    if not terms:
        words = [
            w
            for w in re.findall(r"[A-Za-z]{3,}", prompt)
            if w.lower() not in ("high", "level", "keywords", "json", "low")
        ]
        terms = words[-3:] or ["solar", "system"]
    return {"high_level_keywords": terms[:2], "low_level_keywords": terms[:4]}


def entity_records(prompt: str) -> str:
    lines = [ln.strip() for ln in prompt.splitlines() if len(ln.strip()) > 8]
    body = " ".join(lines[-15:]) if lines else ""
    names = chinese_entities(body) or ["Alpha", "Beta"]

    if '"entities"' in prompt or '"relations"' in prompt:
        entities = [
            {
                "entity_name": name,
                "entity_type": "Concept",
                "description": f"{name} is described in the source document.",
            }
            for name in names
        ]
        relations = [
            {
                "source_entity": left,
                "target_entity": right,
                "relationship_keywords": "related,association",
                "description": f"{left} is related to {right}.",
            }
            for left, right in zip(names, names[1:])
        ]
        return json.dumps(
            {"entities": entities, "relations": relations}, ensure_ascii=False
        )

    statements = [
        f"entity{TUPLE}{n}{TUPLE}Concept{TUPLE}{n} is described in the source document."
        for n in names
    ]
    for left, right in zip(names, names[1:]):
        statements.append(
            f"relation{TUPLE}{left}{TUPLE}{right}{TUPLE}related,association"
            f"{TUPLE}{left} is related to {right}."
        )
    statements.append(COMPLETE)
    return "\n".join(statements)


# An optional per-chat-request delay, in seconds, so an end-to-end test can
# widen the window in which the ingestion pipeline reports itself busy.
_STUB_DELAY = float(os.environ.get("STUB_CHAT_DELAY_SECONDS") or 0)


def completion_for(prompt: str) -> str:
    """Route a chat request to the right canned response.

    The order matters. The answer-generation prompt also mentions "entities" and
    "relationships" (it describes the knowledge-graph context), so a keyword
    match on those words sent RAG answers back as raw extraction records. Match
    the extraction prompt by its own structure instead: it is a ``---Task---``
    asking to *extract* from the input text.
    """
    lowered = prompt.lower()

    # 1. Keyword extraction: asks for the two keyword lists.
    if "high_level_keywords" in lowered or "关键词" in prompt:
        return json.dumps(keywords_payload(prompt), ensure_ascii=False)

    # 2. Entity/relation extraction: an explicit extract task over input text.
    is_extraction = "extract entities and relationships" in lowered or (
        "---input text---" in lowered and "entity_name" in lowered
    )
    if is_extraction:
        return entity_records(prompt)

    # 3. Everything else (RAG answer generation, summaries, VLM captions).
    return "根据提供的上下文，这是一个基于知识图谱的回答。"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # Test-observability endpoint: which chat models were actually asked for.
        if self.path.rstrip("/").endswith("/_observed_models"):
            self._send(
                200,
                {
                    "models": list(observed_models),
                    "image_parts": list(observed_image_parts),
                },
            )
            return
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "stub-chat"}]})
            return
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "bad json"}})
            return

        path = self.path.split("?")[0].rstrip("/")
        # Record which model each chat call asked for, so a test can prove that
        # role-specific models (extract vs query vs keyword) are actually used.
        if path.endswith("/chat/completions"):
            observed_models.append(str(body.get("model") or ""))

        if path.endswith("/embeddings"):
            texts = body.get("input") or []
            if isinstance(texts, str):
                texts = [texts]
            dim = body.get("dimensions") or EMBED_DIM
            data = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": deterministic_vector(t, dim),
                }
                for i, t in enumerate(texts)
            ]
            if body.get("encoding_format") == "base64":
                for item in data:
                    packed = struct.pack(
                        f"<{len(item['embedding'])}f", *item["embedding"]
                    )
                    item["embedding"] = base64.b64encode(packed).decode()
            self._send(
                200,
                {
                    "object": "list",
                    "data": data,
                    "model": body.get("model", "stub"),
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
            return

        if path.endswith("/chat/completions"):
            messages = body.get("messages") or []
            # Count image parts so a test can prove the VLM path received the
            # image, not just a prompt string.
            image_parts = 0
            text_chunks = []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                content = m.get("content", "")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "image_url":
                            image_parts += 1
                        elif part.get("type") == "text":
                            text_chunks.append(str(part.get("text", "")))
                else:
                    text_chunks.append(str(content))
            prompt = "\n".join(text_chunks)
            if image_parts:
                observed_image_parts.append(image_parts)

            if _STUB_DELAY > 0:
                import time as _time

                _time.sleep(_STUB_DELAY)
            content = completion_for(prompt)

            # Streaming: emit OpenAI-style SSE chunks. Without this the server's
            # streaming path receives no deltas and the answer is lost, which
            # looks like a product bug rather than a stub limitation.
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                model_name = body.get("model", "stub")
                # Split into a few deltas so the client sees progressive output.
                step = max(1, len(content) // 3)
                pieces = [content[i : i + step] for i in range(0, len(content), step)]
                for piece in pieces:
                    frame = {
                        "id": "stub-1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(
                        f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode()
                    )
                    self.wfile.flush()
                done = {
                    "id": "stub-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(
                    f"data: {json.dumps(done, ensure_ascii=False)}\n\n".encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send(
                200,
                {
                    "id": "stub-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "stub"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )
            return

        self._send(404, {"error": {"message": f"unsupported path {path}"}})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9622
    print(f"stub listening on http://127.0.0.1:{port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
