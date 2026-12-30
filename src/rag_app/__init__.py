import os

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    ds_path = os.getenv("DATASET_PATH")
    embedding_model = os.getenv("EMBEDDING_MODEL")
    language_model = os.getenv("LANGUAGE_MODEL")

    if not ds_path:
        raise ValueError("DATASET_PATH is not configured")
    if not embedding_model:
        raise ValueError("EMBEDDING_MODEL is not configured")
    if not language_model:
        raise ValueError("LANGUAGE_MODEL is not configured")

    from rag_app.generator import Generator
    from rag_app.helper import load_dataset
    from rag_app.vector_db import VectorDB

    dataset = load_dataset(ds_path)
    vector_db = VectorDB(embedding_model)

    for chunk in dataset:
        vector_db.add_chunk(chunk)
    print("Added Dataset to Database")

    generator = Generator(language_model)
    input_query = input("Ask me a question: ")
    retrieved_knowledge = vector_db.retrieve(input_query)
    print("Retrieved Knowledge: ")
    for chunk, similarity in retrieved_knowledge:
        print(f" - (similarity: {similarity:.2f}) {chunk}")

    context = [
        chunk for chunk, _ in retrieved_knowledge
    ]
    print("Chatbot response: ")
    for token in generator.generate(input_query, context):
        print(token, end="", flush=True)

    print()

if __name__ == "__main__":
    main()