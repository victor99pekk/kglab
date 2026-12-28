"""Upload/download a knowledge graph to/from a Neo4j database."""

import json
import logging
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kglab.kg_export.graph_store.json import _read_graph
from kglab.kg_export.neo4j.builder import _safe_rel_type, ensure_schema

logger = logging.getLogger(__name__)

_STRUCTURAL_RELATIONSHIPS = {"APPEARS_IN", "PART_OF", "NEXT"}


def replace_documents(session, document_ids: list[str]) -> None:
    """Delete existing KG data owned by incoming document IDs.

    Document IDs are stable across content changes, while chunk IDs include the
    chunk text. Removing the old chunks before upload prevents changed documents
    from leaving stale chunks and extracted relationships in Neo4j.
    """
    document_ids = sorted({document_id for document_id in document_ids if document_id})
    if not document_ids:
        return

    record = session.run(
        """
        MATCH (chunk:Chunk)-[:PART_OF]->(document:Document)
        WHERE document.id IN $document_ids
        OPTIONAL MATCH (entity:Entity)-[:APPEARS_IN]->(chunk)
        RETURN collect(DISTINCT chunk.id) AS chunk_ids,
               collect(DISTINCT entity.id) AS entity_ids
        """,
        document_ids=document_ids,
    ).single()
    chunk_ids = list(record["chunk_ids"] or []) if record else []
    entity_ids = list(record["entity_ids"] or []) if record else []

    if chunk_ids:
        # Extracted entity-to-entity relationships are not directly connected
        # to Chunk nodes. Remove replaced chunk IDs from their provenance and
        # delete a relationship only when no other document still supports it.
        # Evidence is retained when other chunks still support the relationship;
        # the current schema cannot safely assign each sentence to one chunk.
        session.run(
            """
            MATCH ()-[relationship]->()
            WHERE NOT type(relationship) IN ['APPEARS_IN', 'PART_OF', 'NEXT']
              AND any(chunk_id IN coalesce(relationship.sourceChunkIds, [])
                      WHERE chunk_id IN $chunk_ids)
            WITH relationship,
                 [chunk_id IN coalesce(relationship.sourceChunkIds, [])
                  WHERE NOT chunk_id IN $chunk_ids] AS remaining_chunk_ids
            SET relationship.sourceChunkIds = remaining_chunk_ids
            WITH relationship, remaining_chunk_ids
            WHERE size(remaining_chunk_ids) = 0
            DELETE relationship
            """,
            chunk_ids=chunk_ids,
        )

    session.run(
        """
        MATCH (chunk:Chunk)-[:PART_OF]->(document:Document)
        WHERE document.id IN $document_ids
        DETACH DELETE chunk
        """,
        document_ids=document_ids,
    )
    session.run(
        """
        MATCH (document:Document)
        WHERE document.id IN $document_ids
        DETACH DELETE document
        """,
        document_ids=document_ids,
    )

    if entity_ids:
        # Remove entities owned only by replaced documents. Entities still
        # mentioned by an unrelated document remain in the graph.
        session.run(
            """
            MATCH (entity:Entity)
            WHERE entity.id IN $entity_ids
              AND NOT EXISTS { MATCH (entity)-[:APPEARS_IN]->(:Chunk) }
            DETACH DELETE entity
            """,
            entity_ids=entity_ids,
        )


def replace_documents_atomic(
    session,
    document_ids: list[str],
    writer,
    *,
    clear_all: bool = False,
) -> None:
    """Replace documents and write new data in one Neo4j transaction.

    ``writer`` receives the transaction object and may use ``tx.run`` or pass
    it to the streaming graph builder.  Any exception rolls back both deletion
    and writes, leaving the previous graph intact.
    """

    def work(tx):
        if clear_all:
            tx.run("MATCH (n) DETACH DELETE n")
        else:
            replace_documents(tx, document_ids)
        writer(tx)

    if hasattr(session, "execute_write"):
        session.execute_write(work)
    elif hasattr(session, "write_transaction"):
        session.write_transaction(work)
    else:
        # Small fake sessions and older drivers can expose an explicit tx API.
        tx = session.begin_transaction()
        try:
            work(tx)
            tx.commit()
        except Exception:
            tx.rollback()
            raise


def _get_connection(
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
):
    """Create a Neo4j driver using explicit values or environment defaults."""
    try:
        from neo4j import GraphDatabase
    except ImportError:
        raise RuntimeError("Install the neo4j extra to use the Neo4j adapter") from None

    uri = uri if uri is not None else os.environ.get("NEO4J_URI", "")
    user = user if user is not None else os.environ.get("NEO4J_USER", "")
    password = password if password is not None else os.environ.get("NEO4J_PASSWORD", "")

    if not uri or not user or not password:
        raise RuntimeError(
            "Neo4j credentials not set. Ensure NEO4J_URI, NEO4J_USER, "
            "and NEO4J_PASSWORD are defined in .env"
        )

    try:
        return GraphDatabase.driver(uri, auth=(user, password))
    except Exception:
        raise RuntimeError(
            "Could not initialize the Neo4j driver. Check connection options."
        ) from None


@contextmanager
def _session(*, uri: str | None, user: str | None, password: str | None):
    # Driver errors can include the URI, credentials or application data.
    try:
        driver = _get_connection(uri=uri, user=user, password=password)
        try:
            with driver.session() as session:
                yield session
        finally:
            driver.close()
    except Exception:
        raise RuntimeError(
            "Neo4j operation failed. Check the neo4j extra, connection and permissions."
        ) from None


def clear_database(
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> None:
    """Delete all nodes and relationships from the Neo4j database."""
    with _session(uri=uri, user=user, password=password) as session:
        session.run("MATCH (n) DETACH DELETE n").consume()


def validate_upload(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project a parsed export to validated upload rows, without a driver."""
    graph, snapshot = _read_graph(data)
    nodes = [dict(attrs, id=key) for key, attrs in graph.nodes(data=True)]
    entity_ids = {e.id for e in snapshot.entities} if snapshot is not None else set()
    mentions: dict[str, list[str]] = defaultdict(list)
    if snapshot is not None:
        for mention, entity in snapshot.membership.items():
            mentions[entity].append(mention)
    for node in nodes:
        # A domain entity can itself have a type named Document or Chunk.
        node.pop("_entity", None)
        if node["id"] in entity_ids:
            node["mentionIds"] = mentions[node["id"]]
            if node.get("type") in ("Document", "Chunk"):
                node["_entity"] = True

    relationships = []
    for source, target, attrs in graph.edges(data=True):
        for index, relation in enumerate(attrs["relations"]):
            record = dict(relation)
            if "source" in record:
                record["evidence_source"] = record.pop("source")
            record.update(source=source, target=target)
            if snapshot is None and index == 0 and len(attrs["predicates"]) == 1:
                for key in (
                    "source_chunk_ids",
                    "source_texts",
                    "description",
                    "evidence_sentence",
                    "source_chunk_id",
                ):
                    if key in attrs:
                        record.setdefault(key, attrs[key])
            relationships.append(record)
    return nodes, relationships


def upload_graph(
    json_path: str | Path,
    clear: bool = False,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> None:
    """Merge a snapshot or legacy JSON export. Reset separately with clear_database().

    Explicit connection values override NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD.
    Uploads retain earlier data, including sources absent from this export.
    """
    if clear:
        raise ValueError(
            "clear=True is no longer supported. Use clear_database() separately for a full reset."
        )
    with Path(json_path).open(encoding="utf-8") as handle:
        nodes, relationships = validate_upload(json.load(handle))

    node_rows = _categorize_nodes(nodes)
    labels = {row["id"]: label for label, rows in node_rows.items() for row in rows}
    with _session(uri=uri, user=user, password=password) as session:
        ensure_schema(session)
        for label, rows in node_rows.items():
            _upload_nodes_batched(session, label, rows)
        _upload_relationships_batched(session, relationships, labels)


BATCH_SIZE = 5000
BATCH_SIZE_REL = 20000

_PROVENANCE_KEYS = (
    "title",
    "url",
    "license",
    "source_domain",
    "scraped_at",
    "crawler",
    "content_hash",
    "inferred_type",
)
_SNAPSHOT_KEYS = (
    "mentionIds",
    "content",
    "language",
    "doc_id",
    "start",
    "end",
)


def _categorize_nodes(nodes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Normalize canonical node records into label-specific upload rows."""
    categorized: dict[str, list[dict[str, Any]]] = {
        "Chunk": [],
        "Document": [],
        "Entity": [],
    }
    for node in nodes:
        node_type = node.get("type", "Entity")
        metadata = node.get("metadata")
        provenance = {
            key: metadata[key]
            for key in _PROVENANCE_KEYS
            if isinstance(metadata, dict) and isinstance(metadata.get(key), str) and metadata[key]
        }
        provenance.update(
            {
                key: node[key]
                for key in (*_PROVENANCE_KEYS, *_SNAPSHOT_KEYS)
                if node.get(key) not in (None, "")
            }
        )

        if node_type == "Chunk" and not node.get("_entity"):
            source = node.get("source", "")
            if isinstance(source, list):
                source = source[0] if source else ""
            categorized["Chunk"].append(
                {
                    "id": node.get("id", ""),
                    "source": source,
                    "text": node.get("text", ""),
                    "tokenCount": node.get("tokenCount", 0),
                    "index": node.get("index", 0),
                    "type": "Chunk",
                    "upload_date": node.get("upload_date", ""),
                    "provenance": provenance,
                }
            )
        elif node_type == "Document" and not node.get("_entity"):
            categorized["Document"].append(
                {
                    "id": node.get("id", ""),
                    "name": node.get("name", ""),
                    "type": "Document",
                    "description": node.get("description", ""),
                    "source": node.get("source", []),
                    "chunk_count": node.get("chunk_count", 0),
                    "upload_date": node.get("upload_date", ""),
                    "provenance": provenance,
                }
            )
        else:
            aliases = node.get("aliases", [])
            if isinstance(aliases, str):
                aliases = [aliases] if aliases else []
            elif not isinstance(aliases, list):
                aliases = list(aliases) if aliases else []
            categorized["Entity"].append(
                {
                    "id": node.get("id", ""),
                    "name": node.get("name", ""),
                    "type": node_type,
                    "aliases": aliases,
                    "description": node.get("description", ""),
                    "importance_score": node.get("importanceScore", 0.0),
                    "confidence_score": node.get("confidenceScore", 1.0),
                    "embedding": node.get("embedding"),
                    "provenance": provenance,
                }
            )
    return categorized


def _upload_nodes_batched(session, label: str, rows: list[dict]) -> None:
    """Upload nodes of a single label in UNWIND batches."""
    if not rows:
        return
    logger.info(f"  Uploading {len(rows)} {label} nodes...")
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset : offset + BATCH_SIZE]
        if label == "Chunk":
            session.run(
                """
                UNWIND $batch AS item
                MERGE (n:Chunk {id: item.id})
                SET n.source = item.source, n.text = item.text,
                    n.tokenCount = item.tokenCount, n.index = item.index,
                    n.type = item.type, n.upload_date = item.upload_date
                SET n += item.provenance
                REMOVE n.entityType
                """,
                batch=batch,
            )
        elif label == "Document":
            session.run(
                """
                UNWIND $batch AS item
                MERGE (n:Document {id: item.id})
                SET n.name = item.name, n.type = item.type,
                    n.description = item.description, n.source = item.source,
                    n.chunk_count = item.chunk_count,
                    n.upload_date = item.upload_date
                SET n += item.provenance
                REMOVE n.entityType
                """,
                batch=batch,
            )
        elif label == "Entity":
            session.run(
                """
                UNWIND $batch AS item
                MERGE (n:Entity {id: item.id})
                SET n.name = item.name, n.type = item.type,
                    n.description = CASE WHEN item.description <> ''
                        THEN item.description ELSE coalesce(n.description, '') END,
                    n.importanceScore = item.importance_score,
                    n.confidenceScore = CASE
                        WHEN item.confidence_score > coalesce(n.confidenceScore, 0)
                        THEN item.confidence_score
                        ELSE coalesce(n.confidenceScore, 0) END,
                    n.embedding = coalesce(item.embedding, n.embedding),
                    n.aliases = reduce(
                        aliases = coalesce(n.aliases, []),
                        alias IN item.aliases |
                        CASE WHEN alias IN aliases THEN aliases ELSE aliases + [alias] END
                    )
                SET n += item.provenance
                REMOVE n.entityType
                """,
                batch=batch,
            )


# Label-filtered relationship patterns — one Cypher query per (src_label, tgt_label) combo
# so that Neo4j can use label-specific indexes on :Chunk(id), :Document(id), :Entity(id).
_LABEL_QUERIES: dict[tuple[str, str], str] = {
    ("Chunk", "Chunk"): "MATCH (a:Chunk {id: row.source}), (b:Chunk {id: row.target})",
    ("Chunk", "Document"): "MATCH (a:Chunk {id: row.source}), (b:Document {id: row.target})",
    ("Chunk", "Entity"): "MATCH (a:Chunk {id: row.source}), (b:Entity {id: row.target})",
    ("Document", "Chunk"): "MATCH (a:Document {id: row.source}), (b:Chunk {id: row.target})",
    ("Document", "Document"): "MATCH (a:Document {id: row.source}), (b:Document {id: row.target})",
    ("Document", "Entity"): "MATCH (a:Document {id: row.source}), (b:Entity {id: row.target})",
    ("Entity", "Chunk"): "MATCH (a:Entity {id: row.source}), (b:Chunk {id: row.target})",
    ("Entity", "Document"): "MATCH (a:Entity {id: row.source}), (b:Document {id: row.target})",
    ("Entity", "Entity"): "MATCH (a:Entity {id: row.source}), (b:Entity {id: row.target})",
}


def _relationship_buckets(
    relationships: list[dict[str, Any]],
    labels: dict[str, str],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Keep distinct domain keys even when Cypher type sanitization collides."""
    aggregated: dict[tuple[str, str, str], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for row in relationships:
        metadata = aggregated[row["source"], row["target"], row["predicate"]]
        if row["predicate"].upper() in _STRUCTURAL_RELATIONSHIPS:
            continue
        for field, single, multiple in (
            ("source_chunk_ids", "source_chunk_id", "source_chunk_ids"),
            ("evidence_sentences", "evidence_sentence", "source_texts"),
        ):
            values = row.get(multiple) or []
            if isinstance(values, str):
                values = [values]
            metadata[field].update(values)
            if row.get(single):
                metadata[field].add(row[single])
        if row.get("description"):
            metadata["descriptions"].add(row["description"])
        # Neo4j property lists cannot hold maps. Encode each citation as a
        # single string to preserve the source/chunk/offset association.
        citation = {
            k: v
            for k, v in row.items()
            if k not in ("source", "target", "predicate", "source_texts", "source_chunk_ids")
        }
        if "evidence_source" in citation:
            citation["source"] = citation.pop("evidence_source")
        if citation:
            metadata["evidence"].add(json.dumps(citation, sort_keys=True, ensure_ascii=False))

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for (source, target, predicate), metadata in aggregated.items():
        buckets[labels[source], labels[target], predicate].append(
            {
                "source": source,
                "target": target,
                "predicate": predicate,
                "evidence": sorted(metadata["evidence"]),
                "evidence_sentences": sorted(metadata["evidence_sentences"]),
                "source_chunk_ids": sorted(metadata["source_chunk_ids"]),
                "description": min(metadata["descriptions"], default=""),
            }
        )
    return buckets


def _upload_relationships_batched(
    session,
    relationships: list[dict[str, Any]],
    id_to_type: dict[str, str],
) -> None:
    """Upload bounded canonical triple batches without requiring APOC."""
    for offset in range(0, len(relationships), BATCH_SIZE_REL):
        input_batch = relationships[offset : offset + BATCH_SIZE_REL]
        buckets = _relationship_buckets(input_batch, id_to_type)

        for (source_label, target_label, name), rows in buckets.items():
            predicate = _safe_rel_type(name)
            if predicate in _STRUCTURAL_RELATIONSHIPS and name.upper() != predicate:
                predicate = "REL_" + predicate
            match_clause = _LABEL_QUERIES[(source_label, target_label)]
            if name.upper() in _STRUCTURAL_RELATIONSHIPS:
                query = f"""
                UNWIND $rows AS row
                {match_clause}
                MERGE (a)-[rel:{predicate}]->(b)
                RETURN count(rel)
                """
            else:
                query = f"""
                UNWIND $rows AS row
                {match_clause}
                MERGE (a)-[rel:{predicate} {{predicate: row.predicate}}]->(b)
                SET rel.evidence = reduce(
                        citations = coalesce(rel.evidence, []),
                        citation IN row.evidence |
                        CASE WHEN citation IN citations
                            THEN citations ELSE citations + [citation] END
                    ),
                    rel.evidenceSentences = reduce(
                        evidence = coalesce(rel.evidenceSentences, []),
                        sentence IN row.evidence_sentences |
                        CASE WHEN sentence IN evidence
                            THEN evidence ELSE evidence + [sentence] END
                    ),
                    rel.sourceChunkIds = reduce(
                        chunks = coalesce(rel.sourceChunkIds, []),
                        chunk_id IN row.source_chunk_ids |
                        CASE WHEN chunk_id IN chunks
                            THEN chunks ELSE chunks + [chunk_id] END
                    ),
                    rel.description = CASE WHEN row.description <> ''
                        THEN row.description ELSE coalesce(rel.description, '') END
                RETURN count(rel)
                """
            session.run(query, rows=rows)


def upload_from_output(
    output_dir: str | Path,
    clear: bool = False,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> None:
    """Upload a knowledge graph from a pipeline output directory to Neo4j."""
    output_dir = Path(output_dir)
    json_path = output_dir / "knowledge_graph.json"

    if not json_path.exists():
        # Try finding in neo4j_import subfolder
        json_path = output_dir / "neo4j_import" / "knowledge_graph.json"

    if not json_path.exists():
        raise FileNotFoundError(
            f"No knowledge_graph.json found in {output_dir}. "
            f"Run the pipeline with 'json' in export_formats first."
        )

    upload_graph(json_path, clear=clear, uri=uri, user=user, password=password)


def download_graph(
    output_path: str | Path,
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> None:
    """Download a legacy traversal view. Neo4j cannot reconstruct an extraction."""
    with _session(uri=uri, user=user, password=password) as session:
        nodes = [
            dict(row["node"])
            for row in session.run(
                "MATCH (n) WHERE n:Document OR n:Chunk OR n:Entity RETURN properties(n) AS node"
            )
        ]
        rows = session.run(
            "MATCH (a)-[r]->(b) "
            "RETURN a.id AS source, b.id AS target, coalesce(r.predicate,type(r)) AS predicate, "
            "r.evidence AS evidence, r.evidenceSentences AS sentences, r.sourceChunkIds AS chunks"
        )
        triples = []
        for row in rows:
            key = (row["source"], row["predicate"], row["target"])
            for index, value in enumerate(row["evidence"] or ["{}"]):
                citation = json.loads(value)
                if "source" in citation:
                    citation["evidence_source"] = citation.pop("source")
                if not index:
                    citation.update(
                        source_texts=row["sentences"] or [], source_chunk_ids=row["chunks"] or []
                    )
                triples.append(dict(citation, subject=key[0], predicate=key[1], object=key[2]))

    if not nodes:
        raise RuntimeError("Neo4j database is empty")
    graph, _ = _read_graph({"entities": nodes, "triples": triples})
    links = [dict(attrs, source=a, target=b) for a, b, attrs in graph.edges(data=True)]
    output = {
        "graph": {"nodes": nodes, "links": links},
        "entities": nodes,
        "triples": triples,
        "stats": {"num_nodes": len(nodes), "num_edges": len(links), "num_triples": len(triples)},
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
