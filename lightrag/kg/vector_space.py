"""Embedding-space provenance shared by vector storage backends.

A vector container (index / collection / table / file) is only usable by the
process that wrote it if both sides agree on the embedding space: the dimension
AND the model. A dimension is not an identity -- two models can both emit 2048
floats and have unrelated vector spaces -- so the model name has to be
*recorded* next to the vectors, never inferred from the dimension.

Only the backends whose container NAME carries no model information need this
(Nano, FAISS and any other single-file store). Milvus, Qdrant and PostgreSQL
encode ``{folded_model}_{dim}d`` in the collection or table name, so a model
change already lands in a different container.

Where the marker lives is each backend's choice among its own metadata -- never
a vector record, which would enter the ANN index and be returned by a search.
This module owns the contents of the marker and the verdict, so backends cannot
drift apart on them.

Verdict rules (deliberately fail-open on absence):

* A container with no marker predates this feature. Adopt the current model
  without refusing: refusing would break every existing deployment on upgrade.
* A container whose marker names a different model is refused. Its vectors are
  not comparable with the ones this process is about to write, and silently
  mixing them returns confident nonsense.
* A container whose marker names the same model is accepted.
* A dimension mismatch is refused regardless of the model name.

Dimension alone is checked by every backend already; the point of this module
is the model half.
"""

from __future__ import annotations

from typing import Any

from lightrag.utils import logger

# Marker keys. Identical across backends so an operator reading a raw file sees
# the same two names.
VECTOR_SPACE_MODEL_KEY = "lightrag_embedding_model"
VECTOR_SPACE_DIM_KEY = "lightrag_embedding_dim"


class VectorSpaceMismatchError(RuntimeError):
    """A vector container was written by a different embedding model."""


def declared_model_name(embedding_func: Any) -> str | None:
    """The embedding model name this instance is configured with, or ``None``.

    The single place that decides what "this instance's model" means, so the
    value compared against a marker is the same value that was written into
    one. ``None`` means "this process cannot say" -- an ``embedding_func`` with
    no usable name.
    """
    if embedding_func is None:
        return None
    for attr in ("effective_model_name", "model_name"):
        value = getattr(embedding_func, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def declared_embedding_dim(embedding_func: Any) -> int | None:
    """The embedding dimension this instance is configured with, or ``None``."""
    value = getattr(embedding_func, "embedding_dim", None)
    return value if isinstance(value, int) and value > 0 else None


def build_marker(embedding_func: Any) -> dict[str, Any]:
    """The marker fields to persist alongside a container's vectors.

    Omitted entries mean "this process cannot say", and an absent field is
    treated as absent evidence rather than a mismatch.
    """
    marker: dict[str, Any] = {}
    model = declared_model_name(embedding_func)
    if model:
        marker[VECTOR_SPACE_MODEL_KEY] = model
    dim = declared_embedding_dim(embedding_func)
    if dim:
        marker[VECTOR_SPACE_DIM_KEY] = dim
    return marker


def check_marker(
    existing: dict[str, Any] | None,
    embedding_func: Any,
    *,
    container: str,
    workspace: str = "",
) -> None:
    """Refuse to use ``container`` when it was built in another embedding space.

    Args:
        existing: The marker previously persisted with the container, or
            ``None`` when it carries none (a container written before this
            check existed).
        embedding_func: The function this process will use.
        container: Human-readable container name, for the error message.
        workspace: Workspace name, for the log line.

    Raises:
        VectorSpaceMismatchError: The container names a different model, or a
            different dimension.
    """
    if not existing:
        # No evidence. Adopt rather than refuse: every container created before
        # this feature has no marker, and refusing would break those
        # deployments on upgrade with no recovery path.
        return

    stored_dim = existing.get(VECTOR_SPACE_DIM_KEY)
    current_dim = declared_embedding_dim(embedding_func)
    if (
        isinstance(stored_dim, int)
        and isinstance(current_dim, int)
        and stored_dim != current_dim
    ):
        raise VectorSpaceMismatchError(
            f"[{workspace}] Vector storage '{container}' was built with "
            f"dimension {stored_dim}, but the current embedding model produces "
            f"{current_dim}. Rebuild this storage before using it: the vectors "
            f"are not comparable."
        )

    stored_model = existing.get(VECTOR_SPACE_MODEL_KEY)
    current_model = declared_model_name(embedding_func)
    if (
        isinstance(stored_model, str)
        and stored_model
        and current_model
        and stored_model != current_model
    ):
        raise VectorSpaceMismatchError(
            f"[{workspace}] Vector storage '{container}' was built with "
            f"embedding model '{stored_model}', but the server is now configured "
            f"with '{current_model}'. The two vector spaces are unrelated even if "
            f"their dimensions match. Clear and re-ingest this knowledge base, or "
            f"point EMBEDDING_MODEL back at '{stored_model}'."
        )


def warn_if_marker_absent(
    existing: dict[str, Any] | None,
    embedding_func: Any,
    *,
    container: str,
    workspace: str = "",
) -> None:
    """Note the one-time adoption of a container that carries no marker."""
    if existing:
        return
    model = declared_model_name(embedding_func)
    if not model:
        return
    logger.info(
        f"[{workspace}] Vector storage '{container}' carries no embedding-model "
        f"marker (written before provenance tracking); adopting '{model}' for it. "
        f"Future model changes will be detected."
    )
