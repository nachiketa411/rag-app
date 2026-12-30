import ollama


class Generator:
    def __init__(self, language_model: str):
        self.language_model = language_model

    def _build_prompt(self, context: list[str]) -> str:
        formatted_context = "\n".join(
            f" - {chunk}" for chunk in context
        )

        return f"""You are a helpful chatbot.
        Use only the following pieces of context to answer the question.
        Don't make up any new information.
        If the context is insufficient, say you don't know.
            
        Context:
        {formatted_context}
        """

    def generate(
            self,
            query: str,
            context: list[str]):
        stream = ollama.chat(
            model=self.language_model,
            messages=[
                {
                    "role": "system",
                    "content": self._build_prompt(context)
                },
                {
                    "role": "user",
                    "content": query
                },
            ],
            stream=True
        )

        for chunk in stream:
            yield chunk["message"]["content"]