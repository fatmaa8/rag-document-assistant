from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


class VectorStore:
    """Small wrapper around Qdrant.

    Uses an in-memory collection by default, so no server or Docker is needed.
    Pass ``path="qdrant_data"`` to keep the index on disk between runs.
    """

    def __init__(self, dim: int, collection: str = "documents", path: str | None = None):
        self.dim = dim
        self.collection = collection
        self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
        self._next_id = 0
        self.reset()

    def reset(self) -> None:
        """Drop and recreate the collection (empty index)."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
        self._next_id = 0

    def add(self, vectors: list[list[float]], payloads: list[dict]) -> int:
        """Store vectors with their metadata. Returns how many were added."""
        if len(vectors) != len(payloads):
            raise ValueError("vectors and payloads must have the same length")

        points = []
        for vector, payload in zip(vectors, payloads):
            points.append(PointStruct(id=self._next_id, vector=vector, payload=payload))
            self._next_id += 1

        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(self, vector: list[float], k: int = 3) -> list[dict]:
        """Return the k most similar payloads, each with a ``score`` field."""
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=k,
            with_payload=True,
        )
        return [{**(point.payload or {}), "score": point.score} for point in result.points]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count
