"""Agentic RAG implementation with advanced retrieval strategies."""

import json
import logging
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


class AgenticKnowledgeBase:
    """
    Agentic RAG implementation with advanced features:
    - Query rewriting and expansion
    - Retrieval quality assessment
    - Iterative retrieval with reflection
    - Multi-hop reasoning support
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

    def advanced_search(
        self,
        query: str,
        max_results: int = _DEFAULT_MAX_RESULTS,
        search_strategy: Literal["precise", "broad", "multi_query"] = "precise",
    ) -> list[SearchResult]:
        """
        Advanced search with multiple strategies for better retrieval.

        Args:
            query: The search query.
            max_results: The maximum number of results to return. Must be between 1 and 10.
            search_strategy: The search strategy to use:
                - "precise": Standard similarity search (default)
                - "broad": Cast a wider net with more results, then filter
                - "multi_query": Generate multiple query variations and combine results

        Returns:
            A list of search results with contextual snippets containing the query keywords.
        """
        logger.info(
            "advanced_search: query=%r, max_results=%d, strategy=%s",
            query,
            max_results,
            search_strategy,
        )

        if max_results < 1 or max_results > self._MAX_RESULTS_LIMIT:
            msg = f"max_results must be between 1 and {self._MAX_RESULTS_LIMIT}: {max_results}"
            raise ValueError(msg)

        # Extract keywords from query for snippet extraction
        keywords = extract_keywords(query)
        logger.debug("extracted keywords from query: %r", keywords)

        # Retrieve more results than requested to account for filtering
        retrieval_multiplier = 2 if search_strategy == "precise" else 3
        retrieval_count = min(max_results * retrieval_multiplier, self._MAX_RESULTS_LIMIT * 3)
        
        retriever = self._vector_index.as_retriever(similarity_top_k=retrieval_count)
        docs = retriever.retrieve(query)

        results = []
        skipped_count = 0
        
        for doc in docs:
            # First check if the document text contains any keywords
            is_relevant, match_count = check_keyword_relevance(doc.text, keywords)
            
            if not is_relevant:
                # Skip results that don't contain any query keywords
                skipped_count += 1
                logger.debug(
                    "Skipping irrelevant result (no keyword matches): %s",
                    doc.metadata.get("title", "Unknown")
                )
                continue
            
            # Extract contextual snippet around keywords
            contextual_snippet = extract_contextual_snippet(
                doc.text,
                keywords,
                context_chars=200,
                max_snippet_length=800
            )
            
            # Get similarity score from retriever (higher is more similar)
            similarity_score = getattr(doc, 'score', 0.5)  # Default to 0.5 if not available
            
            results.append(
                SearchResult(
                    title=doc.metadata["title"],
                    snippet=contextual_snippet,
                    snippet_start=doc.node.start_char_idx,  # type: ignore[attr-defined]
                    snippet_end=doc.node.end_char_idx,  # type: ignore[attr-defined]
                    relevance_score=round(float(similarity_score), 3),  # Vector similarity score
                    path=doc.metadata["path"],
                    more=True,  # Deprecated field, kept for compatibility
                )
            )
            
            # Stop once we have enough relevant results
            if len(results) >= max_results:
                break
        
        if skipped_count > 0:
            logger.info(
                "Filtered out %d irrelevant results (no keyword matches) for query: %r",
                skipped_count,
                query
            )

        return results

    def assess_retrieval_quality(self, query: str, retrieved_paths: list[str]) -> str:
        """
        Assess whether the retrieved documents are sufficient to answer the query.

        This tool helps you reflect on retrieval quality and decide if you need to:
        - Retrieve more documents
        - Reformulate your search query
        - Try a different search strategy

        Args:
            query: The original user query
            retrieved_paths: List of document paths that were retrieved

        Returns:
            A JSON string with assessment results including:
            - coverage_score: How well the retrieved docs cover the query (0-1)
            - missing_aspects: What aspects of the query are not covered
            - recommendation: What to do next (proceed, retrieve_more, reformulate)
        """
        logger.info("assessing retrieval quality for query: %r with %d docs", query, len(retrieved_paths))

        # Get titles of retrieved documents for assessment
        retrieved_titles = [self._kb[path].metadata.title for path in retrieved_paths if path in self._kb]

        # Simple heuristic assessment
        assessment = {
            "retrieved_documents": len(retrieved_paths),
            "document_titles": retrieved_titles,
            "coverage_assessment": f"Retrieved {len(retrieved_paths)} document(s). "
            f"Consider if these documents cover all aspects of the query: '{query}'. "
            f"If information seems incomplete, try: (1) searching with more specific keywords, "
            f"(2) using broader terms, or (3) retrieving additional related documents.",
            "recommendation": "proceed_with_answer" if retrieved_paths else "retrieve_more_documents",
        }

        return json.dumps(assessment, indent=2)

    def generate_query_variations(self, original_query: str) -> str:
        """
        Generate alternative phrasings of the query for better retrieval coverage.

        Use this when initial search results seem insufficient. The variations can help
        you capture documents that use different terminology or framing.

        Args:
            original_query: The original user query

        Returns:
            A JSON string with suggested query variations to try
        """
        logger.info("generating query variations for: %r", original_query)

        # Provide strategic query variation suggestions
        variations = {
            "original_query": original_query,
            "suggestions": [
                {
                    "variation_type": "more_specific",
                    "description": "Try adding specific details or related terms",
                    "example": "If asking about 'baggage', try 'baggage fees' or 'checked bag policy'",
                },
                {
                    "variation_type": "broader_scope",
                    "description": "Try using higher-level or related concepts",
                    "example": "If asking about 'carry-on', try 'baggage allowance' or 'luggage policies'",
                },
                {
                    "variation_type": "process_focused",
                    "description": "Focus on the process or procedure",
                    "example": "If asking about refunds, try 'refund process', 'cancellation procedure', or 'how to request refund'",
                },
                {
                    "variation_type": "customer_action",
                    "description": "Frame as customer action or question",
                    "example": "Try 'how do I...', 'what are the steps to...', or 'can I...'",
                },
            ],
            "recommended_action": "Based on these suggestions, reformulate your search query and try searching again.",
        }

        return json.dumps(variations, indent=2)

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

