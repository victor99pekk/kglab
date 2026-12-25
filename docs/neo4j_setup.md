# Neo4j

Neo4j is optional. KGLab stores complete graphs in JSON or SQLite, and those files remain the authoritative copy. Upload a graph to Neo4j if you want to browse or query it there.

The automated tests use a fake driver. They have not been run against a live server, so try a test database first.

## 1. Install the driver

```bash
uv sync --locked --extra neo4j
```

## 2. Start a server

Use one of these:

```bash
# Docker. Choose your own password.
docker run --name kglab-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/<your-password> neo4j:5
```

```bash
# Homebrew
brew install neo4j
neo4j-admin dbms set-initial-password <your-password>
brew services start neo4j
```

You can also create a cloud instance at [console.neo4j.io](https://console.neo4j.io) and copy its `neo4j+s://` address.

## 3. Set the connection

```bash
export NEO4J_URI=neo4j://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=<your-password>
```

You can pass `uri`, `user` and `password` in Python instead. Do not commit them.

## 4. Upload a graph

Save the graph, then upload the file:

<!-- not run: needs a Neo4j server -->
```python
from kglab import Pipeline, datasets
from kglab.kg_export.graph_db import Neo4jUploader

Pipeline.local().build(datasets.tiny().documents).save("graph.json")
Neo4jUploader().upload("graph.json")
```

The file is checked before a connection is opened. An upload merges nodes and relationships by their IDs, so repeating it does not duplicate them. It never deletes anything: a node that is missing from the new file stays in the database.

Count the nodes in the Neo4j Browser at http://localhost:7474 with `MATCH (n) RETURN count(n)`. An empty database has 7 nodes after this upload.

From a clone, this command uploads an existing file:

```bash
make neo4j-upload GRAPH_PATH=graph.json
```

## 5. Empty the database

**This deletes every node and relationship in the database, including data that did not come from KGLab. It cannot be undone.** It is a separate function so that an upload cannot do it by accident:

<!-- not run: deletes a database -->
```python
from kglab.kg_export.neo4j.upload import clear_database

clear_database()
```

`upload(..., clear=True)` is rejected with an error.

## Streaming from the older pipeline

`Baseline` can write to Neo4j while it builds, with `graph_store_backend="neo4j"`. The result then has `kg["graph"] = None`, no JSON file is written, and `kg["graph_store"]` queries the server. **With this backend, `graph_store_options={"clear": True}` does empty the whole database first.** The notebook [kg_storage_agnostic.ipynb](../tutorial/kg_storage_agnostic.ipynb) shows this older interface.
