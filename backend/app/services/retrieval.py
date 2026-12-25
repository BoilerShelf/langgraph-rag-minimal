"""Sample documents in Qdrant: load them once, then search them.

One collection, dense vectors of 384 dimensions, payload `source`, `chunk_index`, `text`.
"""

import asyncio
import logging
import uuid
from importlib import resources

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import AsyncQdrantClient, models

from app.schemas.query import Chunk
from app.services.embeddings import DIMENSIONS

logger = logging.getLogger("app.retrieval")

CHUNK_SIZE = 260
CHUNK_OVERLAP = 0


def load_chunks() -> list[Chunk]:
    """Read the sample .txt files and split them into chunks. Same files, same chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Chunk] = []
    files = sorted(
        (f for f in resources.files("app.data").iterdir() if f.name.endswith(".txt")),
        key=lambda f: f.name,
    )
    for file in files:
        for index, text in enumerate(splitter.split_text(file.read_text("utf-8"))):
            chunks.append(Chunk(source=file.name, chunk_index=index, text=text))
    return chunks


class Retriever:
    def __init__(
        self, client: AsyncQdrantClient, embedder: Embeddings, collection: str, top_k: int
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.top_k = top_k

    async def ensure_loaded(self) -> int:
        """Create the collection if needed and load the sample documents when it is empty."""
        if not await self.client.collection_exists(self.collection):
            await self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=DIMENSIONS, distance=models.Distance.COSINE
                ),
            )
        existing = (await self.client.count(self.collection, exact=True)).count
        if existing:
            return existing
        chunks = load_chunks()
        vectors = await asyncio.to_thread(self.embedder.embed_documents, [c.text for c in chunks])
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.source}:{c.chunk_index}")),
                vector=vector,
                payload={"source": c.source, "chunk_index": c.chunk_index, "text": c.text},
            )
            for c, vector in zip(chunks, vectors, strict=True)
        ]
        await self.client.upsert(self.collection, points=points, wait=True)
        logger.info("loaded %d chunks into %s", len(points), self.collection)
        return len(points)

    async def search(self, query: str) -> list[Chunk]:
        vector = await asyncio.to_thread(self.embedder.embed_query, query)
        result = await self.client.query_points(
            self.collection, query=vector, limit=self.top_k, with_payload=True
        )
        return [
            Chunk(
                source=p.payload["source"],
                chunk_index=p.payload["chunk_index"],
                text=p.payload["text"],
                score=p.score,
            )
            for p in result.points
            if p.payload
        ]

    async def ping(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False
