import asyncio
import contextvars

import dspy

from ..BaseAgentRAG import BaseRAGAgent

current_session = contextvars.ContextVar("session_id")
pending: dict[str, asyncio.Future] = {}


class QA_RAG_CLI(BaseRAGAgent):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.agent = dspy.ReAct(
            self.signature,
            tools=[
                dspy.Tool(
                    self.store.search_category,
                    name="search_category",
                    desc=self.search_category_tool_doc,
                ),
                dspy.Tool(self.ask_human, name="ask_human"),
            ],
        )

    def ask_human(self, question: str) -> str:
        """Ask the human for help, clarification or missing information.
        Use this when you are stuck, unsure, or need a decision."""
        return input(f"\nAgent asks: {question}\nYour answer: ")
