from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
import os

load_dotenv('.env.local')

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
)

client.create_collection(
    collection_name="colbert-search",
    vectors_config={
        "colbert": models.VectorParams(
            # Size of an individual token vector
            size=128,
            # Distance function for token similarity
            distance=models.Distance.DOT,
            # Enable multi-vector mode with MaxSim
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM,
            ),
            # Disable HNSW indexing
            hnsw_config=models.HnswConfigDiff(m=0),
        ),
    },
)

import uuid

documents = [
    # Document A: Highly relevant - addresses all query aspects
    "When async tasks fail to return database connections, the pool "
    "becomes exhausted and requests start failing. Ensuring "
    "connections are closed after awaits prevents this.",

    # Document B: Partially relevant - mentions some concepts
    "Database resource exhaustion can occur due to limited pool sizes.",

    # Document C: Keyword-stuffed - contains related terms without substance
    "Understanding concurrency, async IO, and database performance in "
    "Python web applications.",

    # Document D: Completely irrelevant
    "Handling training for pythons should be done gradually, starting "
    "with short sessions and increasing duration as the snake becomes "
    "more comfortable.",
]

client.upsert(
    collection_name="colbert-search",
    points=[
        models.PointStruct(
            id=uuid.uuid4().hex,
            vector={
                "colbert": models.Document(
                    text=doc,
                    model="colbert-ir/colbertv2.0",
                )
            },
            payload={
                "text": doc,
            }
        )
        for doc in documents
    ]
)


query = "How can I prevent Python database connection pool exhaustion?"

results = client.query_points(
    collection_name="colbert-search",
    query=models.Document(
        text=query,
        model="colbert-ir/colbertv2.0",
    ),
    using="colbert",
    limit=2,
)


print(results)
