import ollama

from rag_app.helper import cosine_similarity


class VectorDB:
    def __init__(self, embedding_model: str):
        self.embedding_model = embedding_model
        self._database: list[tuple[str, list[float]]] = []

    def _embed(self, text: str):
        return ollama.embed(
            model=self.embedding_model,
            input=text,
        )['embeddings'][0]

    def add_chunk(self, chunk: str) -> None:
        embedding = self._embed(chunk)
        self._database.append((chunk, embedding))

    def retrieve(self, query, top_n=3):
        query_embedding = self._embed(query)
        # temporary list to store (chunk, similarity) pairs
        similarities = []
        for chunk, embedding in self._database:
            similarity = cosine_similarity(query_embedding, embedding)
            similarities.append((chunk, similarity))
        # sort by similarity in descending order, because higher similarity means more relevant chunks
        similarities.sort(key=lambda x: x[1], reverse=True)
        # finally, return the top N most relevant chunks
        return similarities[:top_n]

    def __len__(self) -> int:
        return len(self._database)