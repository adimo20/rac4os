from typing import Any, Literal

import dspy

from ....classification_system.registry import get_classification_system
from ..BaseAgentRAG import BaseRAGAgent
from .registry import registry

ASK_HUMAN_TOOL_DOC = (
    "Ask the human one short question about the item being classified, answerable "
    "in a few words, and get their answer back as evidence. Use it only when the item "
    "is ambiguous and the search results alone cannot decide between candidates."
)


class Base_QA_RAG(BaseRAGAgent):
    CONFIGS = registry

    def __init__(
        self,
        classification_name: Literal["COICOP_2018"],
        **kwargs,
    ) -> None:
        if classification_name not in self.CONFIGS:
            raise ValueError(f"Unknown classification system: {classification_name}")

        super().__init__(
            classification_system=kwargs.pop("classification_system", None)
            or get_classification_system(classification_name),
            **self.CONFIGS[classification_name],
            **kwargs,
        )

        self.classification_name = classification_name

        self.agent = dspy.ReAct(
            self.signature,
            tools=[
                dspy.Tool(
                    self.search_category,
                    name="search_category",
                    desc=self.search_category_tool_doc,
                ),
                dspy.Tool(self.ask_human, name="ask_human", desc=ASK_HUMAN_TOOL_DOC),
            ],
        )

    def search_category(self, query: str, k: int, where: dict | None = None) -> Any:
        """Search the store; overridden in async subclasses."""
        return self.store.search_category(query=query, k=k, where=where)

    def ask_human(self, question: str) -> str:
        """Put one question to a human and return their answer.

        Parameters:
            question (str): one short question, answerable in a few words.

        Returns:
            str: the human's answer, as evidence about the item being classified.

        Raises:
            NotImplementedError: always; subclasses must override this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement ask_human(question) -> str"
        )
