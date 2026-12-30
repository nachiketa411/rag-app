import ollama


class VectorDB:
    def __init__(self, embedding_model: str):
        self.embedding_model = embedding_model
        self._database: list[tuple[str, list[float]]] = []

    def add_chunk(self, chunk: str) -> None:
        embedding = ollama.embed(
            model=self.embedding_model,
            input=chunk,
        )['embeddings'][0]
        self._database.append((chunk, embedding))

    def __len__(self) -> int:
        return len(self._database)