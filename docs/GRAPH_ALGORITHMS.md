# NeuralForge Graph Algorithms

How NeuralForge uses GPU-accelerated graph algorithms via RAPIDS cuGraph to discover structure in your knowledge base.

---

## Overview

NeuralForge maintains a directed knowledge graph where:
- **Nodes** represent experts, concepts, techniques, tools, datasets, models, papers, and institutions
- **Edges** represent relationships (18 types) with temporal validity, confidence scores, and provenance

PageRank and community detection call cuGraph when it is installed and can use a GPU (checked once at startup), and networkx otherwise. BFS traversal, shortest path and the other graph lookups run in Python over the stored edges, on the CPU.

```mermaid
flowchart TD
  start["API starts"] --> imports{"cudf and cugraph import?"}
  imports -- "no" --> cpu["PageRank and communities on networkx"]
  imports -- "yes" --> probe{"A two-node PageRank runs?"}
  probe -- "no: warning in the log" --> cpu
  probe -- "yes" --> gpu["PageRank and communities on cuGraph"]
```

On a DGX Spark, cuGraph's PageRank and community results matched networkx on an unweighted example graph (`scripts/gpu_check.py`).

---

## PageRank

### What It Does

PageRank scores every node by its structural importance in the graph. A node is important if it is connected to other important nodes.

### NeuralForge Use: Expert Authority

PageRank is combined with topic-specific edge counting to produce authority rankings:

```
authority_score = pagerank(expert) * count(topic_edges(expert))
```

This means an expert with high PageRank AND many edges related to a specific topic ranks highest for that topic.

### API

```bash
# Topic-specific authority ranking (experts linked to matching concept nodes)
curl "http://localhost:8090/api/graph/experts-for?topic=quantization"

# Global PageRank scores
curl "http://localhost:8090/api/graph/pagerank"
```

### Example Output

Recorded with `python3 scripts/demo/graph_examples.py`, which puts invented people into a temporary graph, on the `networkx` backend.

```bash
curl -s "http://localhost:8090/api/graph/experts-for?topic=quantization" | jq '{topic, rankings: [.rankings[] | {expert_name, score, edge_count}]}'
```

```json
{
  "topic": "quantization",
  "rankings": [
    {
      "expert_name": "Alex Rivera",
      "score": 0.2551402851172666,
      "edge_count": 2
    },
    {
      "expert_name": "Jordan Taylor",
      "score": 0.13212407000728138,
      "edge_count": 1
    }
  ]
}
```

### Implementation

```python
# cuGraph path (GPU)
result = cugraph.pagerank(graph)

# networkx path (CPU fallback)
scores = nx.pagerank(graph)
```

---

## Louvain Community Detection

### What It Does

The Louvain algorithm partitions the graph into communities by maximizing modularity -- groups of nodes that are more densely connected to each other than to the rest of the graph.

### NeuralForge Use: Expert Clustering

Discovers natural expert clusters:
- Researchers who cite each other
- Authors covering the same domain
- Institutions with shared methodologies

### API

```bash
curl "http://localhost:8090/api/graph/communities"
```

### Example Output

From the same run. Community numbers and member order can change between runs, so the filter sorts them.

```bash
curl -s "http://localhost:8090/api/graph/communities" | jq '{num_communities, total_nodes, communities: ([.communities[] | [.[].name] | sort] | sort)}'
```

```json
{
  "num_communities": 2,
  "total_nodes": 8,
  "communities": [
    [
      "4-bit quantization",
      "Alex Rivera",
      "Jordan Taylor",
      "Sam Okafor",
      "quantization"
    ],
    [
      "Casey Morgan",
      "Riley Chen",
      "retrieval"
    ]
  ]
}
```

### Implementation

```python
# cuGraph path (GPU): Louvain only accepts an undirected graph
partitions, modularity = cugraph.louvain(undirected_graph)

# networkx path (CPU fallback)
communities = nx.community.louvain_communities(graph.to_undirected(), seed=42)
```

---

## BFS Traversal

### What It Does

Breadth-first search walks the graph from a starting node, visiting all reachable nodes up to a specified depth. It does not use cuGraph: it runs in Python over the stored edges, on the CPU.

### NeuralForge Use: Context Enrichment

When building context for a query, BFS traversal from matching expert/concept nodes gathers related knowledge:

```
"Show me everything connected to LoRA within 2 hops"
```

### Filtering

Traversals can be filtered by:
- **Edge types** -- only follow specific relationship types
- **Temporal window** -- only traverse edges valid at a given date

### API

```bash
curl "http://localhost:8090/api/graph/traverse?node_id=abc123&depth=2&edge_types=agrees_with,contradicts"
```

### Implementation

```python
result = engine.traverse(
    node_id="abc123",
    depth=2,
    edge_types=[EdgeType.agrees_with, EdgeType.contradicts],
    as_of="2025-01-01",
)
# result.nodes -- visited nodes
# result.edges -- traversed edges
# result.depth -- max depth reached
```

---

## Shortest Path

### What It Does

Finds the shortest directed path between two nodes in the graph.

### NeuralForge Use: Relationship Discovery

"How is Expert A connected to Concept B?" -- traces the chain of relationships.

### API

```bash
curl "http://localhost:8090/api/graph/shortest-path?source=node_a&target=node_b"
```

### Implementation

```python
path = engine.shortest_path(source_id, target_id)
# Returns list of node IDs from source to target, or empty if no path
```

---

## Contradiction Detection

### What It Does

Scans the graph for conflicting edges -- places where one expert contradicts another, or where agreement and disagreement coexist between the same nodes.

### How It Works

1. Find all `contradicts` and `incompatible_with` edges that hold now
2. Pair each with every `agrees_with` edge between the same two nodes
3. Report it on its own if there is none

### API

```bash
# All contradictions
curl "http://localhost:8090/api/graph/contradictions"

# Topic-filtered
curl "http://localhost:8090/api/graph/contradictions?topic=quantization"
```

### Example Output

From the same run. The topic filter matches an endpoint's name, or the topic and summary that discovery records on an edge.

```bash
curl -s "http://localhost:8090/api/graph/contradictions?topic=quantization" | jq '{count, contradictions: [.contradictions[] | {explanation, edge_a: .edge_a.edge_type, edge_b: .edge_b.edge_type}]}'
```

```json
{
  "count": 1,
  "contradictions": [
    {
      "explanation": "Jordan Taylor contradicts Alex Rivera on quantization",
      "edge_a": "contradicts",
      "edge_b": "contradicts"
    }
  ]
}
```

---

## Temporal Filtering

### What It Does

Every edge in the NeuralForge graph has `valid_from` and `valid_to` timestamps. This enables time-travel queries:

```python
# Walk outward from a node over the edges that held on a specific date
engine.traverse(node_id, depth=2, as_of="2024-06-01")

# Find edges created since a date
changes = engine.find_changes_since("2025-01-01", topic="LoRA")
```

### Use Cases

- **Knowledge evolution** -- "What was the consensus on quantization in 2023?"
- **Change tracking** -- "What new relationships were discovered this month?"
- **Ending a relationship** -- the MCP tool `expire_edge` sets `valid_to` on an edge that no longer holds. Nothing does that by itself: a newer document does not end the relationships of the one it replaces

---

## Auto-Discovery

### What It Does

Every 6 hours (configurable), the discovery worker:

```mermaid
flowchart TD
  timer["Every DISCOVERY_INTERVAL_HOURS (default 6)"] --> pairs["Sample up to 20 expert pairs that discovery has not linked"]
  pairs --> closest["Find their closest two passages"]
  closest --> similar{"Similarity at least 0.65?"}
  similar -- "no" --> skip["Skip the pair"]
  similar -- "yes" --> classify["Model server classifies the two passages"]
  classify -- "no answer" --> failed["Count an error"]
  classify -- "answer" --> accept{"agrees, disagrees or extends, confidence at least 0.6?"}
  accept -- "no" --> skip
  accept -- "yes" --> edge["Add an edge: agrees_with, contradicts or related_to"]
```

1. Takes a random sample of expert pairs that are not yet linked
2. Compares a sample of up to 20 passages from the first expert with the second expert's passages, and keeps the closest pair
3. Skips the pair if the two passages are less similar than `DISCOVERY_MIN_SIMILARITY` (default 0.65)
4. Sends the two passages to NIM for relationship classification
5. Creates graph edges for relationships above the confidence floor (default 0.6)

### Classification Types

| Relationship | Graph Edge |
|:---|:---|
| `agrees` | `agrees_with` |
| `disagrees` | `contradicts` |
| `extends` | `related_to` |
| `unrelated` | No edge created |

### Configuration

```bash
# In .env
DISCOVERY_INTERVAL_HOURS=6
DISCOVERY_PAIRS_PER_RUN=20
DISCOVERY_CONFIDENCE_FLOOR=0.6
DISCOVERY_MIN_SIMILARITY=0.65
```

---

## cuGraph and networkx

NeuralForge uses cuGraph when it is installed and can use a GPU, whatever the graph size, and networkx
otherwise. The two have not been timed against each other here.
