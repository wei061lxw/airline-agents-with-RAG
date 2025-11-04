"""Utilities for extracting contextual snippets from text."""

import re
from bs4 import BeautifulSoup


def strip_html(text: str) -> str:
    """
    Remove HTML tags, data URLs, base64 content, and convert to plain text.
    
    Args:
        text: Text that may contain HTML
        
    Returns:
        Plain text with HTML stripped
    """
    # Remove base64 encoded data URLs (images, SVGs, etc.)
    text = re.sub(r'data:image/[^;]+;base64,[A-Za-z0-9+/=]+', '', text)
    text = re.sub(r'data:[^,]*;base64,[A-Za-z0-9+/=]+', '', text)
    
    # Remove markdown-style data URL links
    text = re.sub(r'\[!\?\]\(data:[^\)]*\)', '', text)
    text = re.sub(r'\[\]\(data:[^\)]*\)', '', text)
    
    soup = BeautifulSoup(text, "html.parser")
    
    # Remove script and style elements entirely
    for script in soup(["script", "style"]):
        script.decompose()
    
    # Get text and normalize whitespace
    plain_text = soup.get_text(separator=" ", strip=True)
    
    # Replace multiple spaces with single space
    plain_text = re.sub(r"\s+", " ", plain_text)
    
    # Remove any remaining isolated brackets or markdown artifacts
    plain_text = re.sub(r'\[\s*\]', '', plain_text)
    
    return plain_text


def extract_keywords(query: str) -> list[str]:
    """
    Extract meaningful keywords from a search query.
    
    Args:
        query: The search query string
        
    Returns:
        List of keywords, prioritizing longer phrases and technical terms
    """
    # Common stop words to filter out
    stop_words = {
        "what", "is", "are", "the", "a", "an", "and", "or", "for", "to", "in", "on", "at",
        "of", "with", "by", "from", "as", "into", "like", "through", "after", "before",
        "how", "where", "when", "why", "which", "who", "does", "do", "can", "could",
        "would", "should", "that", "this", "these", "those", "it", "its", "tell", "me",
        "about", "my", "your", "their", "our"
    }
    
    # Convert to lowercase for processing
    query_lower = query.lower()
    
    # Extract quoted phrases first (high priority)
    quoted_phrases = re.findall(r'"([^"]+)"', query_lower)
    keywords = quoted_phrases.copy()
    
    # Remove quoted parts from query
    query_without_quotes = re.sub(r'"[^"]+"', '', query_lower)
    
    # Extract underscore-connected technical terms (e.g., unit_fuel_type)
    tech_terms = re.findall(r'\b\w+_\w+(?:_\w+)*\b', query_without_quotes)
    keywords.extend(tech_terms)
    
    # Extract remaining words and filter stop words
    words = re.findall(r'\b\w+\b', query_without_quotes)
    filtered_words = [w for w in words if w not in stop_words and len(w) > 2 and w not in tech_terms]
    keywords.extend(filtered_words)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_keywords = []
    for kw in keywords:
        if kw.lower() not in seen:
            seen.add(kw.lower())
            unique_keywords.append(kw)
    
    return unique_keywords


def find_keyword_positions(text: str, keywords: list[str]) -> list[tuple[int, int, str]]:
    """
    Find positions of keywords in text.
    
    Args:
        text: The text to search in
        keywords: List of keywords to find
        
    Returns:
        List of (start_pos, end_pos, keyword) tuples, sorted by position
    """
    positions = []
    text_lower = text.lower()
    
    for keyword in keywords:
        keyword_lower = keyword.lower()
        start = 0
        while True:
            pos = text_lower.find(keyword_lower, start)
            if pos == -1:
                break
            positions.append((pos, pos + len(keyword), keyword))
            start = pos + 1
    
    # Sort by position
    positions.sort(key=lambda x: x[0])
    return positions


def check_keyword_relevance(text: str, keywords: list[str]) -> tuple[bool, int]:
    """
    Check if text contains any of the query keywords.
    
    Args:
        text: Text to check
        keywords: List of keywords from the query
        
    Returns:
        Tuple of (is_relevant, match_count) where is_relevant indicates if text
        contains at least one keyword, and match_count is the number of keywords found
    """
    if not keywords:
        return True, 0
    
    text_lower = text.lower()
    match_count = 0
    
    for keyword in keywords:
        if keyword.lower() in text_lower:
            match_count += 1
    
    # Consider relevant if at least one keyword matches
    is_relevant = match_count > 0
    return is_relevant, match_count


def extract_contextual_snippet(
    text: str,
    keywords: list[str],
    context_chars: int = 200,
    max_snippet_length: int = 800
) -> str:
    """
    Extract a contextual snippet from text around the keywords.
    
    Args:
        text: The full text
        keywords: Keywords to find context around
        context_chars: Number of characters to include before and after each keyword
        max_snippet_length: Maximum total length of the snippet
        
    Returns:
        A contextual snippet with ellipsis indicating truncation
    """
    # Strip HTML first
    plain_text = strip_html(text)
    
    # If text is short enough, return it as-is
    if len(plain_text) <= max_snippet_length:
        return plain_text
    
    # Find keyword positions
    positions = find_keyword_positions(plain_text, keywords)
    
    if not positions:
        # No keywords found, return beginning of text
        snippet = plain_text[:max_snippet_length]
        return snippet + "..." if len(plain_text) > max_snippet_length else snippet
    
    # Find the best region with maximum keyword density
    # Create windows and score them based on how many unique keywords they contain
    best_start = 0
    best_end = min(len(plain_text), max_snippet_length)
    best_score = 0
    
    for pos, end_pos, keyword in positions[:10]:  # Check first 10 keyword positions
        # Define a window around this keyword
        window_start = max(0, pos - context_chars * 2)
        window_end = min(len(plain_text), end_pos + context_chars * 2)
        window_text = plain_text[window_start:window_end].lower()
        
        # Score this window based on how many unique keywords it contains
        score = sum(1 for kw in keywords if kw.lower() in window_text)
        
        if score > best_score:
            best_score = score
            best_start = window_start
            best_end = window_end
    
    # Expand the best region to word boundaries
    while best_start > 0 and plain_text[best_start - 1].isalnum():
        best_start -= 1
    while best_end < len(plain_text) and plain_text[best_end].isalnum():
        best_end += 1
    
    # Extract the best snippet
    snippet = plain_text[best_start:best_end].strip()
    
    # Add ellipsis if truncated
    if best_start > 0:
        snippet = "... " + snippet
    if best_end < len(plain_text):
        snippet = snippet + " ..."
    
    # Truncate if still too long
    if len(snippet) > max_snippet_length:
        # Try to truncate at sentence boundary
        sentences = snippet[:max_snippet_length].split(". ")
        if len(sentences) > 1:
            snippet = ". ".join(sentences[:-1]) + " ..."
        else:
            snippet = snippet[:max_snippet_length].rsplit(" ", 1)[0] + " ..."
    
    return snippet

