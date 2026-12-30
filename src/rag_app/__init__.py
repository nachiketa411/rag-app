import os

from dotenv import load_dotenv

from rag_app.helper import load_dataset
from rag_app.vector_db import VectorDB


def main() -> None:
    load_dotenv()
    ds_path = os.getenv("DATASET_PATH")
    embedding_model = os.environ["EMBEDDING_MODEL"]

    if not ds_path:
        raise ValueError("DATASET_PATH is not configured")
    if not embedding_model:
        raise ValueError("EMBEDDING_MODEL is not configured")

    dataset = load_dataset(ds_path)
    vector_db = VectorDB(embedding_model)

    for i, chunk in enumerate(dataset):
        vector_db.add_chunk(chunk)
        print(f'Added chunk {i + 1}/{len(dataset)} to the database')

if __name__ == "__main__":
    main()