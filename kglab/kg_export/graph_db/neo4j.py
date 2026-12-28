"""Optional Neo4j upload adapter."""

from __future__ import annotations

from pathlib import Path

from kglab.kg_export.graph_db._base import GraphDBUploader
from kglab.kg_export.neo4j.upload import upload_graph


class Neo4jUploader(GraphDBUploader):
    """Merge a JSON graph using explicit settings or NEO4J_* environment values.

    Missing settings are resolved only after file validation. To reset a database,
    call kglab.kg_export.neo4j.upload.clear_database separately.
    """

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        self.uri = uri
        self.user = user
        self.password = password

    def upload(self, json_path: str | Path, clear: bool = False) -> None:
        """Merge records. The legacy clear=True option is rejected before connecting."""
        upload_graph(json_path, clear=clear, uri=self.uri, user=self.user, password=self.password)
