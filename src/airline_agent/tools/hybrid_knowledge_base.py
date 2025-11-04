"""Hybrid RAG implementation combining vector and lexical search with reranking."""

import json
import logging
import math
from typing import Literal

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from pydantic_ai import ModelRetry

from airline_agent.constants import RAG_EMBED_MODEL
from airline_agent.tools.snippet_utils import (
    check_keyword_relevance,
    extract_contextual_snippet,
    extract_keywords,
)
from airline_agent.types.knowledge_base import DirectoryEntry, KBArticle, SearchResult

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    """Convert logit to probability using sigmoid function."""
    return 1 / (1 + math.exp(-x))


class HybridKnowledgeBase:
    """
    Hybrid RAG implementation combining vector and lexical (BM25) search with reranking.

    Features:
    - Vector search for semantic similarity
    - BM25 search for keyword/lexical matching
    - Reciprocal Rank Fusion (RRF) for result merging
    - Cross-encoder reranking for final result ordering
    """

    def __init__(self, kb_path: str, vector_index_path: str):
        with open(kb_path) as f:
            kb_entries: list[KBArticle] = [KBArticle(**article) for article in json.load(f)]
        self._kb: dict[str, KBArticle] = {article.path: article for article in kb_entries}

        storage_context = StorageContext.from_defaults(persist_dir=vector_index_path)
        self._vector_index = load_index_from_storage(
            storage_context=storage_context,
            embed_model=OpenAIEmbedding(model_name=RAG_EMBED_MODEL),
        )

        # Initialize BM25 retriever for lexical search
        # BM25Retriever needs nodes from the index
        self._bm25_retriever = BM25Retriever.from_defaults(
            index=self._vector_index,
            similarity_top_k=20,  # Retrieve more candidates for fusion
        )

        logger.info("Hybrid Knowledge Base initialized with %d articles", len(self._kb))

    def list_directory(self, path: str = "/") -> list[DirectoryEntry]:
        """
        List the contents of a directory in the knowledge base.

        Args:
            path: The path to list. Defaults to the root directory "/".

        Returns:
            A list of directory entries (files only, no subdirectories in this KB).
        """
        logger.info("listing directory: %r", path)
        if path != "/":
            msg = f"Only root directory supported, got: {path}"
            raise ValueError(msg)

        return [
            DirectoryEntry(
                name=article.metadata.title,
                path=article_path,
                type="file",
            )
            for article_path, article in self._kb.items()
        ]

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

    def hybrid_search(
        self,
        query: str,
        max_results: int = _DEFAULT_MAX_RESULTS,
        vector_weight: float = 0.6,
        lexical_weight: float = 0.4,
        rerank: bool = True,
    ) -> list[SearchResult]:
        """
        Hybrid search combining vector and lexical (BM25) search with optional reranking.

        Args:
            query: The search query.
            max_results: Maximum number of results to return (1-10).
            vector_weight: Weight for vector search in fusion (0-1).
            lexical_weight: Weight for lexical search in fusion (0-1).
            rerank: Whether to apply cross-encoder reranking.

        Returns:
            List of search results ranked by hybrid relevance.
        """
        logger.info(
            "hybrid_search: query=%r, max_results=%d, weights=(%.2f, %.2f), rerank=%s",
            query,
            max_results,
            vector_weight,
            lexical_weight,
            rerank,
        )

        if max_results < 1 or max_results > self._MAX_RESULTS_LIMIT:
            msg = f"max_results must be between 1 and {self._MAX_RESULTS_LIMIT}: {max_results}"
            raise ValueError(msg)

        # Extract keywords for snippet extraction and relevance checking
        keywords = extract_keywords(query)
        logger.debug("extracted keywords: %r", keywords)

        # Step 1: Vector Search (semantic similarity)
        vector_retriever = VectorIndexRetriever(
            index=self._vector_index,
            similarity_top_k=max_results * 3,  # Get more candidates
        )
        vector_nodes = vector_retriever.retrieve(query)
        logger.debug("vector search returned %d nodes", len(vector_nodes))

        # Step 2: Lexical Search (BM25 keyword matching)
        lexical_nodes = self._bm25_retriever.retrieve(query)
        logger.debug("BM25 search returned %d nodes", len(lexical_nodes))

        # Step 3: Reciprocal Rank Fusion (RRF)
        fused_nodes = self._reciprocal_rank_fusion(
            vector_nodes,
            lexical_nodes,
            vector_weight,
            lexical_weight,
            k=60,  # RRF constant
        )
        logger.debug("fusion produced %d unique nodes", len(fused_nodes))

        # Step 4: Rerank using cross-encoder (optional)
        if rerank:
            fused_nodes = self._rerank_nodes(query, fused_nodes, max_results * 2)
            logger.debug("reranking produced %d reranked nodes", len(fused_nodes))

        # Step 5: Filter by keyword relevance and create search results
        results = []
        skipped_count = 0

        for node, score in fused_nodes[: max_results * 2]:
            if len(results) >= max_results:
                break

            # Get the article
            doc_path = node.metadata.get("path")
            if not doc_path or doc_path not in self._kb:
                continue

            article = self._kb[doc_path]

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
                max_snippet_length=600,
            )

            # Convert cross-encoder logits to probability using sigmoid
            # Cross-encoder scores can be negative, so we use sigmoid: 1 / (1 + e^(-x))
            # Apply sigmoid if score looks like a logit (typically -10 to +10)
            if -20 < score < 20:
                normalized_score = _sigmoid(float(score))
            else:
                # For RRF scores (0-1 range), use as-is
                normalized_score = min(1.0, max(0.0, float(score)))
            
            results.append(
                SearchResult(
                    title=article.metadata.title,
                    snippet=contextual_snippet,
                    snippet_start=0,
                    snippet_end=len(contextual_snippet),
                    relevance_score=round(normalized_score, 3),  # Round to 3 decimal places
                    path=doc_path,
                    more=True,  # Deprecated field, kept for compatibility
                )
            )

        if skipped_count > 0:
            logger.info("Filtered out %d irrelevant results", skipped_count)

        logger.info("Hybrid search returned %d results", len(results))
        return results

    def _reciprocal_rank_fusion(
        self,
        vector_nodes,
        lexical_nodes,
        vector_weight: float,
        lexical_weight: float,
        k: int = 60,
    ) -> list[tuple]:
        """
        Merge results using Reciprocal Rank Fusion (RRF).

        RRF score = Σ(weight / (k + rank))
        """
        scores: dict[str, float] = {}
        node_map: dict[str, any] = {}

        # Score vector search results
        for rank, node in enumerate(vector_nodes, start=1):
            node_id = node.node.node_id
            scores[node_id] = scores.get(node_id, 0) + (vector_weight / (k + rank))
            node_map[node_id] = node

        # Score lexical search results
        for rank, node in enumerate(lexical_nodes, start=1):
            node_id = node.node.node_id
            scores[node_id] = scores.get(node_id, 0) + (lexical_weight / (k + rank))
            node_map[node_id] = node

        # Sort by combined score
        sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [(node_map[node_id], score) for node_id, score in sorted_nodes]

    def _rerank_nodes(self, query: str, nodes_with_scores: list[tuple], top_n: int) -> list[tuple]:
        """
        Rerank nodes using a cross-encoder model.
        
        This uses sentence-transformers cross-encoder for reranking.
        Falls back to original ranking if the model is not available.
        """
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            # Prepare query-document pairs
            pairs = [(query, node.text[:512]) for node, _ in nodes_with_scores]  # Limit text length

            # Get reranking scores
            rerank_scores = model.predict(pairs)

            # Combine with original scores and resort
            reranked = [
                (node, float(rerank_score))
                for (node, _), rerank_score in zip(nodes_with_scores, rerank_scores, strict=False)
            ]
            reranked.sort(key=lambda x: x[1], reverse=True)

            return reranked[:top_n]

        except ImportError:
            logger.warning("sentence-transformers not available, skipping reranking")
            return nodes_with_scores[:top_n]
        except Exception as e:
            logger.warning("Reranking failed: %s, falling back to original ranking", e)
            return nodes_with_scores[:top_n]

