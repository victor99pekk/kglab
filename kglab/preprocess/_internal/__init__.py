"""Internal utilities shared across preprocessing stages — not pipeline stages themselves."""

from importlib import import_module

from .manifest import SourceManifest, sha256_file, sha256_text, stable_json_hash

__all__ = [
    "BgeTokenCounter",
    "CurationTextProcessor",
    "DEFAULT_BGE_MODEL",
    "SemanticReviewer",
    "SourceManifest",
    "TextSpan",
    "sha256_file",
    "sha256_text",
    "split_text_to_token_limit",
    "stable_json_hash",
]


def __getattr__(name: str):
    """Keep legacy curation exports available without loading the pipeline for manifests."""
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".processing", __name__), name)
