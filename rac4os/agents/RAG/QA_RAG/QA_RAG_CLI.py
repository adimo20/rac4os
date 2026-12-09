from .Base_QA_RAG import Base_QA_RAG


class QA_RAG_CLI(Base_QA_RAG):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def ask_human(self, question: str) -> str:
        """Ask the human for help, clarification or missing information.
        Use this when you are stuck, unsure, or need a decision."""
        return input(f"\nAgent asks: {question}\nYour answer: ")
