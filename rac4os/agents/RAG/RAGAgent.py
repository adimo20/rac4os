from typing import Literal

from ...classification_system.registry import get_classification_system
from .BaseAgentRAG import BaseRAGAgent
from .registry import registry


class RAGAgent(BaseRAGAgent):
    """
    `BaseRAGAgent` with the bundled configurations in front of it.

    `CONFIGS` holds a ready-made signature and search-tool description per shipped
    classification, so only the store, the credentials and the model have to be supplied.
    For your own taxonomy either add an entry to `CONFIGS` or construct `BaseRAGAgent`
    directly; both are the same code path.

    The classification system is resolved from `classification_name` unless you pass a
    `classification_system` of your own, which is what lets one already-built taxonomy be
    shared between classifiers instead of being loaded again per classifier.

    Parameters:
        classification_name (str): a key of `CONFIGS`.
        **kwargs (Any): forwarded to `BaseRAGAgent`, e.g. `store`, `api_key`, `model_name`,
            `output_validation`, or a `classification_system` to use instead of the one
            `classification_name` would resolve to.
    """

    CONFIGS = registry

    def __init__(
        self,
        classification_name: Literal[
            "COICOP_2018", "ICATUS_2016", "SEA_2021", "SEA_2021_REPHRASED"
        ],
        **kwargs,
    ) -> None:
        """
        Looks the configuration up in `CONFIGS` and hands it to the base class.

        Anything you pass yourself is forwarded unchanged, so a bundled entry can be
        overridden per call. The classification system is built from `classification_name`,
        unless one was passed in, in which case that one is used and the name only selects
        the configuration.

        Raises:
            ValueError: if `classification_name` has no entry in `CONFIGS`.
        """
        if classification_name not in self.CONFIGS:
            raise ValueError(f"Unknown classification system: {classification_name}")

        super().__init__(
            classification_system=kwargs.pop("classification_system", None)
            or get_classification_system(classification_name),
            **self.CONFIGS[classification_name],
            **kwargs,
        )

        self.classification_name = classification_name
