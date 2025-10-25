# deduplication.py
"""
Content-based deduplication module for RAG pipeline chunks.

Provides stable chunk ID generation and deduplication strategies
for vector database upserts.

FIXES:
- Better handling of empty text chunks
- Validation to prevent false duplicate detection
- Improved logging and statistics
"""

from __future__ import annotations
from tqdm import tqdm
import hashlib
import logging
from typing import List, Dict, Any, Optional, Set, Literal
from datetime import datetime
from collections import defaultdict

import numpy as np


# ========================================================================
# Stable Chunk ID Generation
# ========================================================================

def generate_content_hash(
        text: str,
        include_token_count: bool = True,
        token_count: Optional[int] = None,
) -> str:
    """
    Generate a content-based hash for a text chunk.

    Parameters
    ----------
    text : str
        The text content to hash
    include_token_count : bool
        Whether to include token count in hash (detects chunking changes)
    token_count : Optional[int]
        Token count to include in hash

    Returns
    -------
    str
        16-character hexadecimal hash
    """
    # Normalize text for consistent hashing
    normalized = text.strip().lower()

    # FIXED: Add marker for empty text to differentiate from actual content
    if not normalized:
        normalized = "__EMPTY_CHUNK__"

    if include_token_count and token_count is not None:
        content = f"{normalized}|tokens:{token_count}"
    else:
        content = normalized

    return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]


def generate_stable_chunk_id(
        chunk: Dict[str, Any],
        strategy: Literal["content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens"
) -> str:
    """
    Generate a stable chunk ID using specified strategy.

    Parameters
    ----------
    chunk : Dict[str, Any]
        Chunk dictionary with 'chunk_text', 'text_chunk', or 'text' field
    strategy : Literal
        ID generation strategy:
        - "content_only": Hash only text content
        - "content_with_tokens": Hash text + token count (default)
        - "legacy": Original implementation (file_name + page + text)
        - "position_based": Use file + page + position (prevents empty chunk collisions)

    Returns
    -------
    str
        Stable chunk ID
    """
    # FIXED: Support multiple text field names
    text = chunk.get('chunk_text') or chunk.get('text_chunk') or chunk.get('text', '')

    if strategy == "content_only":
        return generate_content_hash(text, include_token_count=False)

    elif strategy == "content_with_tokens":
        token_count = (
                chunk.get('chunk_token_count') or
                chunk.get('token_count') or
                chunk.get('token_estimate', 0)
        )
        return generate_content_hash(text, include_token_count=True, token_count=token_count)

    elif strategy == "position_based":
        # NEW: Use position-based ID to prevent empty chunk collisions
        file_name = chunk.get('file_name', 'unknown')
        page_number = chunk.get('page_number', 0)
        chunk_id = chunk.get('chunk_id', '')

        # Extract chunk index from chunk_id if available
        chunk_idx = 0
        if chunk_id:
            parts = chunk_id.split('_chunk_')
            if len(parts) > 1:
                try:
                    chunk_idx = int(parts[-1])
                except:
                    pass

        content = f"{file_name}:page{page_number}:chunk{chunk_idx}:{text[:50]}"
        return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]

    elif strategy == "legacy":
        # Original implementation from token_chunker.py
        file_name = chunk.get('file_name', 'unknown')
        page_number = chunk.get('page_number', 0)
        local_chunk_id = chunk.get('local_chunk_id', 0)
        text_sample = text[:100]
        content = f"{file_name}:{page_number}:{local_chunk_id}:{text_sample}"
        return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def add_stable_ids_to_chunks(
        chunks: List[Dict[str, Any]],
        strategy: Literal["content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens",
        overwrite: bool = False,
) -> List[Dict[str, Any]]:
    """
    Add stable_chunk_id to all chunks in a list.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        List of chunk dictionaries
    strategy : Literal
        ID generation strategy
    overwrite : bool
        Whether to overwrite existing stable_chunk_id fields

    Returns
    -------
    List[Dict[str, Any]]
        Chunks with stable_chunk_id added
    """
    for chunk in chunks:
        if 'stable_chunk_id' not in chunk or overwrite:
            chunk['stable_chunk_id'] = generate_stable_chunk_id(chunk, strategy)

    return chunks


# ========================================================================
# Deduplication Analysis
# ========================================================================

class DeduplicationAnalyzer:
    """
    Analyze duplicate chunks and provide statistics.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.duplicate_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.unique_count = 0
        self.duplicate_count = 0
        self.total_count = 0
        self.empty_chunk_count = 0  # NEW

    def analyze_chunks(
            self,
            chunks: List[Dict[str, Any]],
            id_strategy: Literal[
                "content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens"
    ) -> Dict[str, Any]:
        """
        Analyze chunks for duplicates.

        Parameters
        ----------
        chunks : List[Dict[str, Any]]
            List of chunks to analyze
        id_strategy : Literal
            Strategy for generating stable IDs

        Returns
        -------
        Dict[str, Any]
            Analysis results with statistics
        """
        self.duplicate_map.clear()
        self.total_count = len(chunks)
        self.empty_chunk_count = 0

        # FIXED: Count empty chunks separately
        for chunk in chunks:
            text = chunk.get('chunk_text') or chunk.get('text_chunk') or chunk.get('text', '')
            if not text or not text.strip():
                self.empty_chunk_count += 1

        # Group chunks by stable_chunk_id
        for chunk in chunks:
            if 'stable_chunk_id' not in chunk:
                chunk['stable_chunk_id'] = generate_stable_chunk_id(chunk, id_strategy)

            stable_id = chunk['stable_chunk_id']
            self.duplicate_map[stable_id].append(chunk)

        # Calculate statistics
        self.unique_count = len(self.duplicate_map)
        self.duplicate_count = self.total_count - self.unique_count

        duplicate_groups = {
            stable_id: group
            for stable_id, group in self.duplicate_map.items()
            if len(group) > 1
        }

        dedup_rate = (self.duplicate_count / self.total_count * 100) if self.total_count > 0 else 0
        empty_rate = (self.empty_chunk_count / self.total_count * 100) if self.total_count > 0 else 0

        stats = {
            'total_chunks': self.total_count,
            'unique_chunks': self.unique_count,
            'duplicate_chunks': self.duplicate_count,
            'empty_chunks': self.empty_chunk_count,
            'deduplication_rate_pct': round(dedup_rate, 2),
            'empty_chunk_rate_pct': round(empty_rate, 2),
            'duplicate_group_count': len(duplicate_groups),
            'largest_duplicate_group': max((len(g) for g in duplicate_groups.values()), default=0),
        }

        # FIXED: Better logging with warnings
        self.logger.info("=" * 70)
        self.logger.info("DEDUPLICATION ANALYSIS")
        self.logger.info("=" * 70)
        self.logger.info(f"Total chunks: {stats['total_chunks']}")
        self.logger.info(f"Unique chunks: {stats['unique_chunks']}")
        self.logger.info(f"Duplicate chunks: {stats['duplicate_chunks']} ({stats['deduplication_rate_pct']}%)")
        self.logger.info(f"Empty chunks: {stats['empty_chunks']} ({stats['empty_chunk_rate_pct']}%)")

        # FIXED: Warn about suspicious deduplication rates
        if stats['deduplication_rate_pct'] > 50:
            self.logger.warning("⚠️  WARNING: High deduplication rate (>50%)!")
            self.logger.warning("   This may indicate:")
            self.logger.warning("   - Many empty chunks from failed text extraction")
            self.logger.warning("   - Repeated content in source documents")
            self.logger.warning("   - Incorrect chunking parameters")

        if stats['empty_chunk_rate_pct'] > 50:
            self.logger.error("❌ CRITICAL: >50% of chunks are empty!")
            self.logger.error("   Text extraction has failed. Fix your PDF processing pipeline.")

        if stats['unique_chunks'] == 1 and stats['total_chunks'] > 100:
            self.logger.error("❌ CRITICAL: Only 1 unique chunk from {stats['total_chunks']} chunks!")
            self.logger.error("   All chunks are identical (likely all empty).")
            self.logger.error("   Try using 'position_based' ID strategy to preserve empty chunks.")

        self.logger.info("=" * 70)

        return stats

    def get_duplicate_groups(self, min_group_size: int = 2) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get groups of duplicate chunks.

        Parameters
        ----------
        min_group_size : int
            Minimum number of chunks to be considered a duplicate group

        Returns
        -------
        Dict[str, List[Dict[str, Any]]]
            Map of stable_chunk_id to list of duplicate chunks
        """
        return {
            stable_id: group
            for stable_id, group in self.duplicate_map.items()
            if len(group) >= min_group_size
        }

    def get_unique_chunks(self) -> List[Dict[str, Any]]:
        """
        Get one representative chunk for each unique stable_chunk_id.

        Returns
        -------
        List[Dict[str, Any]]
            List of unique chunks (first occurrence)
        """
        return [group[0] for group in self.duplicate_map.values()]


# ========================================================================
# Deduplication Strategies
# ========================================================================

class ChunkDeduplicator:
    """
    Deduplicate chunks with various strategies.
    """

    def __init__(
            self,
            id_strategy: Literal[
                "content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens",
            logger: Optional[logging.Logger] = None,
    ):
        self.id_strategy = id_strategy
        self.logger = logger or logging.getLogger(__name__)

    def deduplicate_chunks(
            self,
            chunks: List[Dict[str, Any]],
            strategy: Literal["keep_first", "keep_last", "merge_metadata"] = "merge_metadata",
    ) -> List[Dict[str, Any]]:
        """
        Deduplicate chunks based on stable_chunk_id.

        Parameters
        ----------
        chunks : List[Dict[str, Any]]
            Chunks to deduplicate
        strategy : Literal
            Deduplication strategy:
            - "keep_first": Keep first occurrence
            - "keep_last": Keep last occurrence
            - "merge_metadata": Merge metadata from all occurrences

        Returns
        -------
        List[Dict[str, Any]]
            Deduplicated chunks
        """
        if not chunks:
            self.logger.warning("No chunks to deduplicate")
            return []

        # Add stable IDs
        add_stable_ids_to_chunks(chunks, self.id_strategy)

        # FIXED: Count empty chunks
        empty_count = sum(1 for c in chunks
                          if not (c.get('chunk_text') or c.get('text_chunk') or c.get('text', '')).strip())

        if empty_count > len(chunks) * 0.5:
            self.logger.warning(f"⚠️  {empty_count}/{len(chunks)} chunks are empty!")
            self.logger.warning("   Consider using skip_empty=True in chunking to avoid this.")

        # Group by stable_chunk_id
        groups = defaultdict(list)
        for chunk in tqdm(chunks, desc="[DEDUP] Grouping", unit="chunk"):
            groups[chunk['stable_chunk_id']].append(chunk)

        # Apply strategy
        deduplicated = []
        for stable_id, group in tqdm(groups.items(), desc="[DEDUP] Resolving Duplicates", unit="group"):
            if len(group) == 1:
                deduplicated.append(group[0])
            else:
                if strategy == "keep_first":
                    deduplicated.append(group[0])
                elif strategy == "keep_last":
                    deduplicated.append(group[-1])
                elif strategy == "merge_metadata":
                    merged = self._merge_chunk_metadata(group)
                    deduplicated.append(merged)

        removed = len(chunks) - len(deduplicated)

        self.logger.info("=" * 70)
        self.logger.info(f"DEDUPLICATION COMPLETE")
        self.logger.info("=" * 70)
        self.logger.info(f"Input: {len(chunks)} chunks")
        self.logger.info(f"Output: {len(deduplicated)} unique chunks")
        self.logger.info(f"Removed: {removed} duplicates")
        self.logger.info("=" * 70)

        return deduplicated

    def _merge_chunk_metadata(self, group: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge metadata from duplicate chunks.

        Parameters
        ----------
        group : List[Dict[str, Any]]
            List of duplicate chunks

        Returns
        -------
        Dict[str, Any]
            Merged chunk with combined metadata
        """
        # Start with first chunk
        merged = group[0].copy()

        # Collect all source files
        source_files = []
        source_pages = []

        for chunk in group:
            file_name = chunk.get('file_name')
            if file_name and file_name not in source_files:
                source_files.append(file_name)

            page_info = {
                'file': file_name,
                'page': chunk.get('page_number')
            }
            if page_info not in source_pages:
                source_pages.append(page_info)

        # Add merged metadata
        merged['source_files'] = source_files
        merged['source_pages'] = source_pages
        merged['occurrence_count'] = len(group)
        merged['first_seen_file'] = group[0].get('file_name')
        merged['last_seen_file'] = group[-1].get('file_name')

        return merged


# ========================================================================
# Vector Database Deduplication
# ========================================================================

class VectorDBDeduplicator:
    """
    Deduplicate chunks against existing vector database.
    """

    def __init__(
            self,
            id_strategy: Literal[
                "content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens",
            logger: Optional[logging.Logger] = None,
    ):
        self.id_strategy = id_strategy
        self.logger = logger or logging.getLogger(__name__)

    def filter_existing_chunks(
            self,
            new_chunks: List[Dict[str, Any]],
            existing_ids: Set[str],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Filter chunks that already exist in vector database.

        Parameters
        ----------
        new_chunks : List[Dict[str, Any]]
            New chunks to check
        existing_ids : Set[str]
            Set of stable_chunk_ids already in database

        Returns
        -------
        tuple[List[Dict[str, Any]], List[Dict[str, Any]]]
            (chunks_to_add, chunks_to_skip)
        """
        # Ensure all chunks have stable IDs
        add_stable_ids_to_chunks(new_chunks, self.id_strategy)

        chunks_to_add = []
        chunks_to_skip = []

        for chunk in new_chunks:
            stable_id = chunk['stable_chunk_id']
            if stable_id in existing_ids:
                chunks_to_skip.append(chunk)
            else:
                chunks_to_add.append(chunk)

        self.logger.info(
            f"Filtered {len(new_chunks)} chunks: "
            f"{len(chunks_to_add)} new, {len(chunks_to_skip)} existing"
        )

        return chunks_to_add, chunks_to_skip

    def get_chunks_for_upsert(
            self,
            new_chunks: List[Dict[str, Any]],
            existing_ids: Set[str],
            update_strategy: Literal["skip", "update_metadata", "force_update"] = "skip",
    ) -> List[Dict[str, Any]]:
        """
        Get chunks that should be upserted to vector database.

        Parameters
        ----------
        new_chunks : List[Dict[str, Any]]
            New chunks to process
        existing_ids : Set[str]
            Set of stable_chunk_ids already in database
        update_strategy : Literal
            How to handle existing chunks:
            - "skip": Skip all existing chunks
            - "update_metadata": Update metadata but reuse embeddings
            - "force_update": Re-embed and update all

        Returns
        -------
        List[Dict[str, Any]]
            Chunks to upsert
        """
        add_stable_ids_to_chunks(new_chunks, self.id_strategy)

        if update_strategy == "skip":
            chunks_to_upsert = [
                chunk for chunk in new_chunks
                if chunk['stable_chunk_id'] not in existing_ids
            ]
        elif update_strategy == "update_metadata":
            # Mark existing chunks for metadata-only update
            chunks_to_upsert = []
            for chunk in new_chunks:
                if chunk['stable_chunk_id'] in existing_ids:
                    chunk['_metadata_only_update'] = True
                chunks_to_upsert.append(chunk)
        else:  # force_update
            chunks_to_upsert = new_chunks

        self.logger.info(
            f"Upsert strategy '{update_strategy}': "
            f"{len(chunks_to_upsert)}/{len(new_chunks)} chunks to process"
        )

        return chunks_to_upsert


# ========================================================================
# Convenience Functions
# ========================================================================

def deduplicate_chunks_simple(
        chunks: List[Dict[str, Any]],
        strategy: Literal["keep_first", "keep_last", "merge_metadata"] = "merge_metadata",
        id_strategy: Literal["content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens",
        logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Simple convenience function for chunk deduplication.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to deduplicate
    strategy : Literal
        Deduplication strategy
    id_strategy : Literal
        ID generation strategy
        - Use "position_based" if you have many empty chunks from different pages
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    List[Dict[str, Any]]
        Deduplicated chunks
    """
    deduplicator = ChunkDeduplicator(id_strategy=id_strategy, logger=logger)
    return deduplicator.deduplicate_chunks(chunks, strategy=strategy)


def analyze_duplicates(
        chunks: List[Dict[str, Any]],
        id_strategy: Literal["content_only", "content_with_tokens", "legacy", "position_based"] = "content_with_tokens",
        logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """
    Simple convenience function for duplicate analysis.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to analyze
    id_strategy : Literal
        ID generation strategy
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    Dict[str, Any]
        Analysis statistics
    """
    analyzer = DeduplicationAnalyzer(logger=logger)
    return analyzer.analyze_chunks(chunks, id_strategy=id_strategy)


def filter_empty_chunks(
        chunks: List[Dict[str, Any]],
        logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    NEW: Remove empty chunks from list.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to filter
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    List[Dict[str, Any]]
        Non-empty chunks only
    """
    non_empty = []
    empty_count = 0

    for chunk in chunks:
        text = chunk.get('chunk_text') or chunk.get('text_chunk') or chunk.get('text', '')
        if text and text.strip():
            non_empty.append(chunk)
        else:
            empty_count += 1

    if logger:
        logger.info(f"Filtered out {empty_count} empty chunks, kept {len(non_empty)} non-empty chunks")

    return non_empty


__all__ = [
    'generate_content_hash',
    'generate_stable_chunk_id',
    'add_stable_ids_to_chunks',
    'DeduplicationAnalyzer',
    'ChunkDeduplicator',
    'VectorDBDeduplicator',
    'deduplicate_chunks_simple',
    'analyze_duplicates',
    'filter_empty_chunks',
]


# # deduplication.py
# """
# Content-based deduplication module for RAG pipeline chunks.
#
# Provides stable chunk ID generation and deduplication strategies
# for vector database upserts.
# """
#
# from __future__ import annotations
# from tqdm import tqdm
# import hashlib
# import logging
# from typing import List, Dict, Any, Optional, Set, Literal
# from datetime import datetime
# from collections import defaultdict
#
# import numpy as np
#
#
# # ========================================================================
# # Stable Chunk ID Generation
# # ========================================================================
#
# def generate_content_hash(
#         text: str,
#         include_token_count: bool = True,
#         token_count: Optional[int] = None,
# ) -> str:
#     """
#     Generate a content-based hash for a text chunk.
#
#     Parameters
#     ----------
#     text : str
#         The text content to hash
#     include_token_count : bool
#         Whether to include token count in hash (detects chunking changes)
#     token_count : Optional[int]
#         Token count to include in hash
#
#     Returns
#     -------
#     str
#         16-character hexadecimal hash
#     """
#     # Normalize text for consistent hashing
#     normalized = text.strip().lower()
#
#     if include_token_count and token_count is not None:
#         content = f"{normalized}|tokens:{token_count}"
#     else:
#         content = normalized
#
#     return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]
#
#
# def generate_stable_chunk_id(
#         chunk: Dict[str, Any],
#         strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens"
# ) -> str:
#     """
#     Generate a stable chunk ID using specified strategy.
#
#     Parameters
#     ----------
#     chunk : Dict[str, Any]
#         Chunk dictionary with 'text' or 'text_chunk' field
#     strategy : Literal
#         ID generation strategy:
#         - "content_only": Hash only text content
#         - "content_with_tokens": Hash text + token count (default)
#         - "legacy": Original implementation (file_name + page + text)
#
#     Returns
#     -------
#     str
#         Stable chunk ID
#     """
#     text = chunk.get('text_chunk') or chunk.get('text', '')
#
#     if strategy == "content_only":
#         return generate_content_hash(text, include_token_count=False)
#
#     elif strategy == "content_with_tokens":
#         token_count = chunk.get('token_count') or chunk.get('token_estimate', 0)
#         return generate_content_hash(text, include_token_count=True, token_count=token_count)
#
#     elif strategy == "legacy":
#         # Original implementation from token_chunker.py
#         file_name = chunk.get('file_name', 'unknown')
#         page_number = chunk.get('page_number', 0)
#         local_chunk_id = chunk.get('local_chunk_id', 0)
#         text_sample = text[:100]
#         content = f"{file_name}:{page_number}:{local_chunk_id}:{text_sample}"
#         return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]
#
#     else:
#         raise ValueError(f"Unknown strategy: {strategy}")
#
#
# def add_stable_ids_to_chunks(
#         chunks: List[Dict[str, Any]],
#         strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens",
#         overwrite: bool = False,
# ) -> List[Dict[str, Any]]:
#     """
#     Add stable_chunk_id to all chunks in a list.
#
#     Parameters
#     ----------
#     chunks : List[Dict[str, Any]]
#         List of chunk dictionaries
#     strategy : Literal
#         ID generation strategy
#     overwrite : bool
#         Whether to overwrite existing stable_chunk_id fields
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         Chunks with stable_chunk_id added
#     """
#     for chunk in chunks:
#         if 'stable_chunk_id' not in chunk or overwrite:
#             chunk['stable_chunk_id'] = generate_stable_chunk_id(chunk, strategy)
#
#     return chunks
#
#
# # ========================================================================
# # Deduplication Analysis
# # ========================================================================
#
# class DeduplicationAnalyzer:
#     """
#     Analyze duplicate chunks and provide statistics.
#     """
#
#     def __init__(self, logger: Optional[logging.Logger] = None):
#         self.logger = logger or logging.getLogger(__name__)
#         self.duplicate_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
#         self.unique_count = 0
#         self.duplicate_count = 0
#         self.total_count = 0
#
#     def analyze_chunks(
#             self,
#             chunks: List[Dict[str, Any]],
#             id_strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens"
#     ) -> Dict[str, Any]:
#         """
#         Analyze chunks for duplicates.
#
#         Parameters
#         ----------
#         chunks : List[Dict[str, Any]]
#             List of chunks to analyze
#         id_strategy : Literal
#             Strategy for generating stable IDs
#
#         Returns
#         -------
#         Dict[str, Any]
#             Analysis results with statistics
#         """
#         self.duplicate_map.clear()
#         self.total_count = len(chunks)
#
#         # Group chunks by stable_chunk_id
#         for chunk in chunks:
#             if 'stable_chunk_id' not in chunk:
#                 chunk['stable_chunk_id'] = generate_stable_chunk_id(chunk, id_strategy)
#
#             stable_id = chunk['stable_chunk_id']
#             self.duplicate_map[stable_id].append(chunk)
#
#         # Calculate statistics
#         self.unique_count = len(self.duplicate_map)
#         self.duplicate_count = self.total_count - self.unique_count
#
#         duplicate_groups = {
#             stable_id: group
#             for stable_id, group in self.duplicate_map.items()
#             if len(group) > 1
#         }
#
#         dedup_rate = (self.duplicate_count / self.total_count * 100) if self.total_count > 0 else 0
#
#         stats = {
#             'total_chunks': self.total_count,
#             'unique_chunks': self.unique_count,
#             'duplicate_chunks': self.duplicate_count,
#             'deduplication_rate_pct': round(dedup_rate, 2),
#             'duplicate_group_count': len(duplicate_groups),
#             'largest_duplicate_group': max((len(g) for g in duplicate_groups.values()), default=0),
#         }
#
#         self.logger.info(f"Deduplication Analysis:")
#         self.logger.info(f"  Total: {stats['total_chunks']}")
#         self.logger.info(f"  Unique: {stats['unique_chunks']}")
#         self.logger.info(f"  Duplicates: {stats['duplicate_chunks']} ({stats['deduplication_rate_pct']}%)")
#
#         return stats
#
#     def get_duplicate_groups(self, min_group_size: int = 2) -> Dict[str, List[Dict[str, Any]]]:
#         """
#         Get groups of duplicate chunks.
#
#         Parameters
#         ----------
#         min_group_size : int
#             Minimum number of chunks to be considered a duplicate group
#
#         Returns
#         -------
#         Dict[str, List[Dict[str, Any]]]
#             Map of stable_chunk_id to list of duplicate chunks
#         """
#         return {
#             stable_id: group
#             for stable_id, group in self.duplicate_map.items()
#             if len(group) >= min_group_size
#         }
#
#     def get_unique_chunks(self) -> List[Dict[str, Any]]:
#         """
#         Get one representative chunk for each unique stable_chunk_id.
#
#         Returns
#         -------
#         List[Dict[str, Any]]
#             List of unique chunks (first occurrence)
#         """
#         return [group[0] for group in self.duplicate_map.values()]
#
#
# # ========================================================================
# # Deduplication Strategies
# # ========================================================================
#
# class ChunkDeduplicator:
#     """
#     Deduplicate chunks with various strategies.
#     """
#
#     def __init__(
#             self,
#             id_strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens",
#             logger: Optional[logging.Logger] = None,
#     ):
#         self.id_strategy = id_strategy
#         self.logger = logger or logging.getLogger(__name__)
#
#     def deduplicate_chunks(
#             self,
#             chunks: List[Dict[str, Any]],
#             strategy: Literal["keep_first", "keep_last", "merge_metadata"] = "merge_metadata",
#     ) -> List[Dict[str, Any]]:
#         """
#         Deduplicate chunks using specified strategy.
#
#         Parameters
#         ----------
#         chunks : List[Dict[str, Any]]
#             List of chunks to deduplicate
#         strategy : Literal
#             Deduplication strategy:
#             - "keep_first": Keep first occurrence
#             - "keep_last": Keep last occurrence
#             - "merge_metadata": Merge metadata from all occurrences
#
#         Returns
#         -------
#         List[Dict[str, Any]]
#             Deduplicated chunks
#         """
#         # Ensure all chunks have stable IDs
#         add_stable_ids_to_chunks(chunks, self.id_strategy)
#
#         # Group by stable_chunk_id
#         groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
#         for chunk in tqdm(chunks, desc="[DEDUP] Grouping", unit="chunk"):
#             groups[chunk['stable_chunk_id']].append(chunk)
#
#         # Apply strategy
#         deduplicated = []
#         for stable_id, group in tqdm(groups.items(), desc="[DEDUP] Resolving Duplicates", unit="group"):
#             if len(group) == 1:
#                 deduplicated.append(group[0])
#             else:
#                 if strategy == "keep_first":
#                     deduplicated.append(group[0])
#                 elif strategy == "keep_last":
#                     deduplicated.append(group[-1])
#                 elif strategy == "merge_metadata":
#                     merged = self._merge_chunk_metadata(group)
#                     deduplicated.append(merged)
#
#         self.logger.info(
#             f"Deduplicated {len(chunks)} chunks → {len(deduplicated)} unique "
#             f"(removed {len(chunks) - len(deduplicated)} duplicates)"
#         )
#
#         return deduplicated
#
#     def _merge_chunk_metadata(self, group: List[Dict[str, Any]]) -> Dict[str, Any]:
#         """
#         Merge metadata from duplicate chunks.
#
#         Parameters
#         ----------
#         group : List[Dict[str, Any]]
#             List of duplicate chunks
#
#         Returns
#         -------
#         Dict[str, Any]
#             Merged chunk with combined metadata
#         """
#         # Start with first chunk
#         merged = group[0].copy()
#
#         # Collect all source files
#         source_files = []
#         source_pages = []
#
#         for chunk in group:
#             file_name = chunk.get('file_name')
#             if file_name and file_name not in source_files:
#                 source_files.append(file_name)
#
#             page_info = {
#                 'file': file_name,
#                 'page': chunk.get('page_number')
#             }
#             if page_info not in source_pages:
#                 source_pages.append(page_info)
#
#         # Add merged metadata
#         merged['source_files'] = source_files
#         merged['source_pages'] = source_pages
#         merged['occurrence_count'] = len(group)
#         merged['first_seen_file'] = group[0].get('file_name')
#         merged['last_seen_file'] = group[-1].get('file_name')
#
#         return merged
#
#
# # ========================================================================
# # Vector Database Deduplication
# # ========================================================================
#
# class VectorDBDeduplicator:
#     """
#     Deduplicate chunks against existing vector database.
#     """
#
#     def __init__(
#             self,
#             id_strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens",
#             logger: Optional[logging.Logger] = None,
#     ):
#         self.id_strategy = id_strategy
#         self.logger = logger or logging.getLogger(__name__)
#
#     def filter_existing_chunks(
#             self,
#             new_chunks: List[Dict[str, Any]],
#             existing_ids: Set[str],
#     ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
#         """
#         Filter chunks that already exist in vector database.
#
#         Parameters
#         ----------
#         new_chunks : List[Dict[str, Any]]
#             New chunks to check
#         existing_ids : Set[str]
#             Set of stable_chunk_ids already in database
#
#         Returns
#         -------
#         tuple[List[Dict[str, Any]], List[Dict[str, Any]]]
#             (chunks_to_add, chunks_to_skip)
#         """
#         # Ensure all chunks have stable IDs
#         add_stable_ids_to_chunks(new_chunks, self.id_strategy)
#
#         chunks_to_add = []
#         chunks_to_skip = []
#
#         for chunk in new_chunks:
#             stable_id = chunk['stable_chunk_id']
#             if stable_id in existing_ids:
#                 chunks_to_skip.append(chunk)
#             else:
#                 chunks_to_add.append(chunk)
#
#         self.logger.info(
#             f"Filtered {len(new_chunks)} chunks: "
#             f"{len(chunks_to_add)} new, {len(chunks_to_skip)} existing"
#         )
#
#         return chunks_to_add, chunks_to_skip
#
#     def get_chunks_for_upsert(
#             self,
#             new_chunks: List[Dict[str, Any]],
#             existing_ids: Set[str],
#             update_strategy: Literal["skip", "update_metadata", "force_update"] = "skip",
#     ) -> List[Dict[str, Any]]:
#         """
#         Get chunks that should be upserted to vector database.
#
#         Parameters
#         ----------
#         new_chunks : List[Dict[str, Any]]
#             New chunks to process
#         existing_ids : Set[str]
#             Set of stable_chunk_ids already in database
#         update_strategy : Literal
#             How to handle existing chunks:
#             - "skip": Skip all existing chunks
#             - "update_metadata": Update metadata but reuse embeddings
#             - "force_update": Re-embed and update all
#
#         Returns
#         -------
#         List[Dict[str, Any]]
#             Chunks to upsert
#         """
#         add_stable_ids_to_chunks(new_chunks, self.id_strategy)
#
#         if update_strategy == "skip":
#             chunks_to_upsert = [
#                 chunk for chunk in new_chunks
#                 if chunk['stable_chunk_id'] not in existing_ids
#             ]
#         elif update_strategy == "update_metadata":
#             # Mark existing chunks for metadata-only update
#             chunks_to_upsert = []
#             for chunk in new_chunks:
#                 if chunk['stable_chunk_id'] in existing_ids:
#                     chunk['_metadata_only_update'] = True
#                 chunks_to_upsert.append(chunk)
#         else:  # force_update
#             chunks_to_upsert = new_chunks
#
#         self.logger.info(
#             f"Upsert strategy '{update_strategy}': "
#             f"{len(chunks_to_upsert)}/{len(new_chunks)} chunks to process"
#         )
#
#         return chunks_to_upsert
#
#
# # ========================================================================
# # Convenience Functions
# # ========================================================================
#
# def deduplicate_chunks_simple(
#         chunks: List[Dict[str, Any]],
#         strategy: Literal["keep_first", "keep_last", "merge_metadata"] = "merge_metadata",
#         id_strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens",
#         logger: Optional[logging.Logger] = None,
# ) -> List[Dict[str, Any]]:
#     """
#     Simple convenience function for chunk deduplication.
#
#     Parameters
#     ----------
#     chunks : List[Dict[str, Any]]
#         Chunks to deduplicate
#     strategy : Literal
#         Deduplication strategy
#     id_strategy : Literal
#         ID generation strategy
#     logger : Optional[logging.Logger]
#         Logger instance
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         Deduplicated chunks
#     """
#     deduplicator = ChunkDeduplicator(id_strategy=id_strategy, logger=logger)
#     return deduplicator.deduplicate_chunks(chunks, strategy=strategy)
#
#
# def analyze_duplicates(
#         chunks: List[Dict[str, Any]],
#         id_strategy: Literal["content_only", "content_with_tokens", "legacy"] = "content_with_tokens",
#         logger: Optional[logging.Logger] = None,
# ) -> Dict[str, Any]:
#     """
#     Simple convenience function for duplicate analysis.
#
#     Parameters
#     ----------
#     chunks : List[Dict[str, Any]]
#         Chunks to analyze
#     id_strategy : Literal
#         ID generation strategy
#     logger : Optional[logging.Logger]
#         Logger instance
#
#     Returns
#     -------
#     Dict[str, Any]
#         Analysis statistics
#     """
#     analyzer = DeduplicationAnalyzer(logger=logger)
#     return analyzer.analyze_chunks(chunks, id_strategy=id_strategy)
#
#
# __all__ = [
#     'generate_content_hash',
#     'generate_stable_chunk_id',
#     'add_stable_ids_to_chunks',
#     'DeduplicationAnalyzer',
#     'ChunkDeduplicator',
#     'VectorDBDeduplicator',
#     'deduplicate_chunks_simple',
#     'analyze_duplicates',
# ]
