"""
chroma_client.py

Centralized ChromaDB Client Manager
Prevents singleton conflicts by providing a single shared client instance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Dict, Any
import chromadb
from chromadb.api import ClientAPI


class ChromaClientManager:
    """
    Singleton manager for ChromaDB client.
    Ensures only one client instance exists per path.
    """

    _instances: Dict[str, ClientAPI] = {}
    _logger: Optional[logging.Logger] = None

    @classmethod
    def get_client(
            cls,
            chroma_path: str | Path,
            logger: Optional[logging.Logger] = None,
    ) -> ClientAPI:
        """
        Get or create a ChromaDB client for the given path.

        Parameters
        ----------
        chroma_path : str | Path
            Path to ChromaDB storage directory
        logger : Optional[logging.Logger]
            Logger instance

        Returns
        -------
        ClientAPI
            ChromaDB client instance
        """
        if logger:
            cls._logger = logger

        # Normalize path
        path_str = str(Path(chroma_path).resolve())

        # Return existing client if available
        if path_str in cls._instances:
            if cls._logger:
                cls._logger.debug(f"Reusing existing ChromaDB client for: {path_str}")
            return cls._instances[path_str]

        # Create new client
        try:
            if cls._logger:
                cls._logger.info(f"Creating new ChromaDB client for: {path_str}")

            client = chromadb.PersistentClient(
                path=path_str,
                settings=chromadb.Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )

            cls._instances[path_str] = client

            if cls._logger:
                cls._logger.info(f"✅ ChromaDB client created successfully")

            return client

        except Exception as e:
            if cls._logger:
                cls._logger.error(f"Failed to create ChromaDB client: {e}")
            raise

    @classmethod
    def get_collection(
            cls,
            chroma_path: str | Path,
            collection_name: str,
            create_if_missing: bool = True,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Get or create a collection from the managed client.

        Parameters
        ----------
        chroma_path : str | Path
            Path to ChromaDB storage
        collection_name : str
            Name of the collection
        create_if_missing : bool
            Create collection if it doesn't exist
        logger : Optional[logging.Logger]
            Logger instance

        Returns
        -------
        Collection
            ChromaDB collection
        """
        client = cls.get_client(chroma_path, logger)

        try:
            collection = client.get_collection(name=collection_name)
            if logger:
                logger.info(f"✅ Connected to collection '{collection_name}'")
            return collection

        except Exception as e:
            if create_if_missing:
                if logger:
                    logger.info(f"Collection '{collection_name}' not found. Creating...")

                collection = client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )

                if logger:
                    logger.info(f"✅ Created collection '{collection_name}'")

                return collection
            else:
                if logger:
                    logger.error(f"Collection '{collection_name}' not found and create_if_missing=False")
                raise

    @classmethod
    def reset_client(cls, chroma_path: str | Path):
        """
        Reset and remove a client instance.

        Parameters
        ----------
        chroma_path : str | Path
            Path to ChromaDB storage
        """
        path_str = str(Path(chroma_path).resolve())

        if path_str in cls._instances:
            del cls._instances[path_str]
            if cls._logger:
                cls._logger.info(f"Reset ChromaDB client for: {path_str}")

    @classmethod
    def reset_all(cls):
        """Reset all client instances."""
        cls._instances.clear()
        if cls._logger:
            cls._logger.info("Reset all ChromaDB clients")


# Convenience function
def get_chroma_client(
        chroma_path: str | Path,
        logger: Optional[logging.Logger] = None,
) -> ClientAPI:
    """
    Get ChromaDB client instance (convenience function).

    Parameters
    ----------
    chroma_path : str | Path
        Path to ChromaDB storage
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    ClientAPI
        ChromaDB client
    """
    return ChromaClientManager.get_client(chroma_path, logger)


def get_chroma_collection(
        chroma_path: str | Path,
        collection_name: str,
        create_if_missing: bool = True,
        logger: Optional[logging.Logger] = None,
):
    """
    Get ChromaDB collection (convenience function).

    Parameters
    ----------
    chroma_path : str | Path
        Path to ChromaDB storage
    collection_name : str
        Collection name
    create_if_missing : bool
        Create if doesn't exist
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    Collection
        ChromaDB collection
    """
    return ChromaClientManager.get_collection(
        chroma_path,
        collection_name,
        create_if_missing,
        logger
    )


__all__ = [
    "ChromaClientManager",
    "get_chroma_client",
    "get_chroma_collection",
]


# """
# chroma_client.py
#
# Centralized ChromaDB Client Manager
# Prevents singleton conflicts by providing a single shared client instance.
# """
#
# from __future__ import annotations
#
# import logging
# from pathlib import Path
# from typing import Optional, Dict, Any
# import chromadb
# from chromadb.api import ClientAPI
#
#
# class ChromaClientManager:
#     """
#     Singleton manager for ChromaDB client.
#     Ensures only one client instance exists per path.
#     """
#
#     _instances: Dict[str, ClientAPI] = {}
#     _logger: Optional[logging.Logger] = None
#
#     @classmethod
#     def get_client(
#             cls,
#             chroma_path: str | Path,
#             logger: Optional[logging.Logger] = None,
#     ) -> ClientAPI:
#         """
#         Get or create a ChromaDB client for the given path.
#
#         Parameters
#         ----------
#         chroma_path : str | Path
#             Path to ChromaDB storage directory
#         logger : Optional[logging.Logger]
#             Logger instance
#
#         Returns
#         -------
#         ClientAPI
#             ChromaDB client instance
#         """
#         if logger:
#             cls._logger = logger
#
#         # Normalize path
#         path_str = str(Path(chroma_path).resolve())
#
#         # Return existing client if available
#         if path_str in cls._instances:
#             if cls._logger:
#                 cls._logger.debug(f"Reusing existing ChromaDB client for: {path_str}")
#             return cls._instances[path_str]
#
#         # Create new client
#         try:
#             if cls._logger:
#                 cls._logger.info(f"Creating new ChromaDB client for: {path_str}")
#
#             client = chromadb.PersistentClient(
#                 path=path_str,
#                 settings=chromadb.Settings(
#                     anonymized_telemetry=False,
#                     allow_reset=True,
#                 )
#             )
#
#             cls._instances[path_str] = client
#
#             if cls._logger:
#                 cls._logger.info(f"✅ ChromaDB client created successfully")
#
#             return client
#
#         except Exception as e:
#             if cls._logger:
#                 cls._logger.error(f"Failed to create ChromaDB client: {e}")
#             raise
#
#     @classmethod
#     def get_collection(
#             cls,
#             chroma_path: str | Path,
#             collection_name: str,
#             create_if_missing: bool = True,
#             logger: Optional[logging.Logger] = None,
#     ):
#         """
#         Get or create a collection from the managed client.
#
#         Parameters
#         ----------
#         chroma_path : str | Path
#             Path to ChromaDB storage
#         collection_name : str
#             Name of the collection
#         create_if_missing : bool
#             Create collection if it doesn't exist
#         logger : Optional[logging.Logger]
#             Logger instance
#
#         Returns
#         -------
#         Collection
#             ChromaDB collection
#         """
#         client = cls.get_client(chroma_path, logger)
#
#         try:
#             collection = client.get_collection(name=collection_name)
#             if logger:
#                 logger.info(f"✅ Connected to collection '{collection_name}'")
#             return collection
#
#         except Exception as e:
#             if create_if_missing:
#                 if logger:
#                     logger.info(f"Collection '{collection_name}' not found. Creating...")
#
#                 collection = client.create_collection(
#                     name=collection_name,
#                     metadata={"hnsw:space": "cosine"}
#                 )
#
#                 if logger:
#                     logger.info(f"✅ Created collection '{collection_name}'")
#
#                 return collection
#             else:
#                 if logger:
#                     logger.error(f"Collection '{collection_name}' not found and create_if_missing=False")
#                 raise
#
#     @classmethod
#     def reset_client(cls, chroma_path: str | Path):
#         """
#         Reset and remove a client instance.
#
#         Parameters
#         ----------
#         chroma_path : str | Path
#             Path to ChromaDB storage
#         """
#         path_str = str(Path(chroma_path).resolve())
#
#         if path_str in cls._instances:
#             del cls._instances[path_str]
#             if cls._logger:
#                 cls._logger.info(f"Reset ChromaDB client for: {path_str}")
#
#     @classmethod
#     def reset_all(cls):
#         """Reset all client instances."""
#         cls._instances.clear()
#         if cls._logger:
#             cls._logger.info("Reset all ChromaDB clients")
#
#
# # Convenience function
# def get_chroma_client(
#         chroma_path: str | Path,
#         logger: Optional[logging.Logger] = None,
# ) -> ClientAPI:
#     """
#     Get ChromaDB client instance (convenience function).
#
#     Parameters
#     ----------
#     chroma_path : str | Path
#         Path to ChromaDB storage
#     logger : Optional[logging.Logger]
#         Logger instance
#
#     Returns
#     -------
#     ClientAPI
#         ChromaDB client
#     """
#     return ChromaClientManager.get_client(chroma_path, logger)
#
#
# def get_chroma_collection(
#         chroma_path: str | Path,
#         collection_name: str,
#         create_if_missing: bool = True,
#         logger: Optional[logging.Logger] = None,
# ):
#     """
#     Get ChromaDB collection (convenience function).
#
#     Parameters
#     ----------
#     chroma_path : str | Path
#         Path to ChromaDB storage
#     collection_name : str
#         Collection name
#     create_if_missing : bool
#         Create if doesn't exist
#     logger : Optional[logging.Logger]
#         Logger instance
#
#     Returns
#     -------
#     Collection
#         ChromaDB collection
#     """
#     return ChromaClientManager.get_collection(
#         chroma_path,
#         collection_name,
#         create_if_missing,
#         logger
#     )
#
#
# __all__ = [
#     "ChromaClientManager",
#     "get_chroma_client",
#     "get_chroma_collection",
# ]
