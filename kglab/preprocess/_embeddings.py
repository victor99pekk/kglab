"""Lazy, per-stage sentence encoder for optional semantic preprocessing."""

from collections.abc import Callable, Sequence

Encoder = Callable[[list[str]], Sequence[Sequence[float]]]


def load_encoder(model_name: str) -> Encoder:
    """Load only when a caller needs embeddings and no encoder was supplied."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Semantic preprocessing requires sentence-transformers. "
            "Install it with: uv sync --extra embeddings"
        ) from error

    model = SentenceTransformer(model_name)

    def encode(texts: list[str]) -> Sequence[Sequence[float]]:
        vectors: Sequence[Sequence[float]] = model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors

    return encode
