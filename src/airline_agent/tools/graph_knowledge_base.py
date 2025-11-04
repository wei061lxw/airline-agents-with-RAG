"""Graph RAG implementation with knowledge graph-based retrieval."""

import json
import logging
import re
from collections import defaultdict
from typing import Literal

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding  # type: ignore[import-untyped]
from pydantic_ai import ModelRetry

from airline_agent.constants import RAG_EMBED_MODEL
from airline_agent.tools.snippet_utils import (
    check_keyword_relevance,
    extract_contextual_snippet,
    extract_keywords,
)
from airline_agent.types.knowledge_base import DirectoryEntry, KBArticle, SearchResult

logger = logging.getLogger(__name__)


class KnowledgeGraphNode:
    """Represents a node in the knowledge graph."""

    def __init__(self, path: str, title: str, entities: set[str]):
        self.path = path
        self.title = title
        self.entities = entities  # Key entities/concepts in this document
        self.neighbors: dict[str, float] = {}  # path -> edge weight


class GraphKnowledgeBase:
    """
    Graph RAG implementation that builds and traverses a knowledge graph.

    Features:
    - Entity extraction from documents
    - Relationship mapping between documents
    - Graph traversal for related document discovery
    - Combined vector + graph-based ranking
    """

    def __init__(self, kb_path: str, vector_index_path: str):
        with open(kb_path) as f:
            kb_entries: list[KBArticle] = [KBArticle(**article) for article in json.load(f)]
        self._kb: dict[str, KBArticle] = {article.path: article for article in kb_entries}

        storage_context = StorageContext.from_defaults(persist_dir=vector_index_path)
        self._vector_index = load_index_from_storage(
            storage_context, embed_model=OpenAIEmbedding(model_name=RAG_EMBED_MODEL)
        )
        if not isinstance(self._vector_index, VectorStoreIndex):
            msg = "index is not a VectorStoreIndex"
            raise TypeError(msg)

        # Build knowledge graph
        logger.info("Building knowledge graph from %d documents...", len(self._kb))
        self._graph = self._build_knowledge_graph()
        logger.info(
            "Knowledge graph built with %d nodes and %d edges",
            len(self._graph),
            sum(len(node.neighbors) for node in self._graph.values())
        )

    def _extract_entities(self, text: str) -> set[str]:
        """
        Extract key entities and concepts from text.

        Focuses on:
        - Field names (snake_case identifiers)
        - Technical terms (uppercase abbreviations)
        - Process names (like policy names, procedures)
        - Common phrases and concepts
        """
        entities = set()

        # Extract snake_case identifiers (field names)
        field_names = re.findall(r'\b[a-z]+_[a-z_]+\b', text.lower())
        entities.update(field_names)

        # Extract table names (schema.table format)
        table_names = re.findall(r'\b[a-z_]+\.[a-z_]+\b', text.lower())
        entities.update(table_names)

        # Extract uppercase technical terms (3+ chars)
        tech_terms = re.findall(r'\b[A-Z]{3,}\b', text)
        entities.update(term.lower() for term in tech_terms)

        # Extract version numbers
        versions = re.findall(r'v\d+\.\d+', text.lower())
        entities.update(versions)

        # Extract common process phrases
        process_patterns = [
            r'data correction logic',
            r'population process',
            r'etl process',
            r'validation logic',
            r'data source',
            r'primary source',
            r'secondary source',
        ]
        for pattern in process_patterns:
            if re.search(pattern, text.lower()):
                entities.add(pattern.replace(' ', '_'))

        return entities

    def _calculate_document_similarity(self, doc1_entities: set[str], doc2_entities: set[str]) -> float:
        """Calculate similarity between two documents based on shared entities."""
        if not doc1_entities or not doc2_entities:
            return 0.0

        # Jaccard similarity
        intersection = len(doc1_entities & doc2_entities)
        union = len(doc1_entities | doc2_entities)

        return intersection / union if union > 0 else 0.0

    def _build_knowledge_graph(self) -> dict[str, KnowledgeGraphNode]:
        """Build a knowledge graph from all documents."""
        graph: dict[str, KnowledgeGraphNode] = {}

        # Step 1: Extract entities from each document
        for path, article in self._kb.items():
            entities = self._extract_entities(article.content)
            node = KnowledgeGraphNode(path, article.metadata.title, entities)
            graph[path] = node

        # Step 2: Build edges based on shared entities
        paths = list(graph.keys())
        for i, path1 in enumerate(paths):
            for path2 in paths[i + 1:]:
                node1 = graph[path1]
                node2 = graph[path2]

                similarity = self._calculate_document_similarity(node1.entities, node2.entities)

                # Create edges if similarity is above threshold
                if similarity > 0.1:  # At least 10% overlap
                    node1.neighbors[path2] = similarity
                    node2.neighbors[path1] = similarity

        return graph

    def get_article(self, path: str) -> str:
        """
        Get a knowledge base article by its path.

        Args:
            path: The absolute path of the knowledge base article.

        Returns:
            The contents of the knowledge base article.
        """
        logger.info("getting knowledge base article: %r", path)
        if path not in self._kb:
            msg = f"knowledge base article not found: {path}"
            raise ModelRetry(msg)
        return self._kb[path].content

    _DEFAULT_MAX_RESULTS = 5
    _MAX_RESULTS_LIMIT = 10

    def graph_search(
        self,
        query: str,
        max_results: int = _DEFAULT_MAX_RESULTS,
        traversal_depth: int = 2,
    ) -> list[SearchResult]:
        """
        Graph-based search using knowledge graph traversal.

        Args:
            query: The search query.
            max_results: The maximum number of results to return. Must be between 1 and 10.
            traversal_depth: How many hops to traverse in the graph (1-3).

        Returns:
            A list of search results ranked by graph relevance and vector similarity.
        """
        logger.info(
            "graph_search: query=%r, max_results=%d, depth=%d",
            query,
            max_results,
            traversal_depth
        )

        if max_results < 1 or max_results > self._MAX_RESULTS_LIMIT:
            msg = f"max_results must be between 1 and {self._MAX_RESULTS_LIMIT}: {max_results}"
            raise ValueError(msg)

        # Extract keywords and entities from query
        keywords = extract_keywords(query)
        query_entities = self._extract_entities(query)
        logger.debug("extracted keywords: %r, entities: %r", keywords, query_entities)

        # Step 1: Get seed documents from vector search
        retrieval_count = max_results * 2
        retriever = self._vector_index.as_retriever(similarity_top_k=retrieval_count)
        docs = retriever.retrieve(query)

        # Step 2: Graph traversal from seed documents
        visited_paths: set[str] = set()
        path_scores: dict[str, float] = {}  # Combined score

        for doc in docs:
            doc_path = doc.metadata["path"]
            if doc_path not in self._graph:
                continue

            # Score from vector search
            vector_score = doc.score if hasattr(doc, 'score') else 0.5

            # Add seed document
            if doc_path not in visited_paths:
                visited_paths.add(doc_path)
                path_scores[doc_path] = vector_score

            # Traverse graph to find related documents
            if traversal_depth > 0:
                self._traverse_graph(
                    doc_path,
                    query_entities,
                    traversal_depth,
                    visited_paths,
                    path_scores,
                    vector_score * 0.7  # Decay score for neighbors
                )

        # Step 3: Filter by keyword relevance and extract snippets
        results = []
        skipped_count = 0

        # Sort by combined score
        ranked_paths = sorted(path_scores.items(), key=lambda x: x[1], reverse=True)

        for doc_path, graph_score in ranked_paths:
            if len(results) >= max_results:
                break

            article = self._kb.get(doc_path)
            if not article:
                continue

            # Check keyword relevance
            is_relevant, match_count = check_keyword_relevance(article.content, keywords)

            if not is_relevant:
                skipped_count += 1
                logger.debug("Skipping irrelevant result: %s", article.metadata.title)
                continue

            # Extract contextual snippet
            contextual_snippet = extract_contextual_snippet(
                article.content,
                keywords,
                context_chars=200,
                max_snippet_length=600
            )

            # Normalize graph score for compatibility
            normalized_score = min(1.0, max(0.0, float(graph_score)))
            
            results.append(
                SearchResult(
                    title=article.metadata.title,
                    snippet=contextual_snippet,
                    snippet_start=0,
                    snippet_end=len(contextual_snippet),
                    relevance_score=round(normalized_score, 3),
                    more=True,
                    path=doc_path,
                )
            )

        if skipped_count > 0:
            logger.info("Filtered out %d irrelevant results for query: %r", skipped_count, query)

        logger.info(
            "Graph search returned %d results (explored %d documents)",
            len(results),
            len(visited_paths)
        )

        return results

    def _traverse_graph(
        self,
        start_path: str,
        query_entities: set[str],
        depth: int,
        visited: set[str],
        scores: dict[str, float],
        base_score: float,
    ) -> None:
        """
        Traverse the knowledge graph to find related documents.

        Args:
            start_path: Starting document path
            query_entities: Entities extracted from query
            depth: Remaining depth to traverse
            visited: Set of already visited paths
            scores: Dictionary to accumulate path scores
            base_score: Score to propagate (decays with depth)
        """
        if depth <= 0 or start_path not in self._graph:
            return

        node = self._graph[start_path]

        # Visit neighbors
        for neighbor_path, edge_weight in node.neighbors.items():
            if neighbor_path in visited:
                # Update score if this path offers a better score
                new_score = base_score * edge_weight
                if new_score > scores.get(neighbor_path, 0):
                    scores[neighbor_path] = new_score
                continue

            neighbor_node = self._graph[neighbor_path]

            # Calculate entity overlap with query
            entity_overlap = len(query_entities & neighbor_node.entities)
            entity_bonus = entity_overlap * 0.1  # Bonus for matching query entities

            # Combined score: base score * edge weight + entity bonus
            neighbor_score = (base_score * edge_weight) + entity_bonus

            visited.add(neighbor_path)
            scores[neighbor_path] = neighbor_score

            # Continue traversal with decayed score
            if depth > 1:
                self._traverse_graph(
                    neighbor_path,
                    query_entities,
                    depth - 1,
                    visited,
                    scores,
                    neighbor_score * 0.6  # Decay for next level
                )

    def get_related_documents(self, path: str, max_results: int = 5) -> list[dict[str, str]]:
        """
        Get documents related to a given document via graph relationships.

        Args:
            path: Document path to find relations for
            max_results: Maximum number of related documents to return

        Returns:
            List of related documents with titles and paths
        """
        if path not in self._graph:
            return []

        node = self._graph[path]

        # Sort neighbors by edge weight
        related = sorted(node.neighbors.items(), key=lambda x: x[1], reverse=True)[:max_results]

        return [
            {
                "title": self._kb[rel_path].metadata.title,
                "path": rel_path,
                "relevance": f"{weight:.2f}"
            }
            for rel_path, weight in related
            if rel_path in self._kb
        ]

    def list_directory(self, directory: str) -> list[DirectoryEntry]:
        """
        List all the files and directories in a given directory.

        Args:
            directory: The absolute path of the directory to list.

        Returns:
            A list of files and directories in the given directory.
        """
        logger.info("listing directory: %r", directory)
        if not directory.startswith("/"):
            msg = f"directory must be an absolute path starting with '/': {directory}"
            raise ValueError(msg)
        if not directory.endswith("/"):
            directory += "/"

        entries: set[DirectoryEntry] = set()
        for path in self._kb:
            if not path.startswith(directory):
                continue
            suffix = path[len(directory) :]
            if "/" not in suffix:
                entries.add(DirectoryEntry(name=suffix, kind="file"))
            else:
                dir_name = suffix.split("/", 1)[0]
                entries.add(DirectoryEntry(name=dir_name, kind="directory"))

        return sorted(entries, key=lambda e: e.name)

