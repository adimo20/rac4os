from typing import Any

import dspy

from rac4os.classification_system.BaseClassificationSystem import ClassificationSystem

from ..._vector_database.Retriever import Retriever


class BaseRAGAgent(dspy.Module):
    """
    Classifies an item with the retriever exposed to the model as a tool.

    A `dspy.ReAct` agent gets one tool, `search_category`, and decides for itself how often
    and with which query to use it. Where the linear pipeline is bound by its single
    initial query, this agent can reformulate and search again when the candidates it got
    back do not fit, which is what makes it the approach to reach for when retrieval is the
    part that fails.

    The cost of that is variance: how many model calls an item takes is decided by the
    model, not by you.

    Parameters:
        classification_system (ClassificationSystem): the taxonomy to classify against, built by you or resolved from a dataset name with `get_classification_system`. Only the flat interface is used, so a `ClassificationSystem` is enough; a `HierarchicalClassificationSystem` is accepted and is what a registered dataset resolves to.
        api_key (str): credential for the LM provider.
        model_name (str): LiteLLM model identifier, e.g. "openai/gpt-4o-mini".
        signature (type[dspy.Signature]): the I/O contract; its docstring is the system
            prompt. Exactly one output field name must contain "code", which is the field
            the predicted code is read from.
        search_category_tool_doc (str): tool description the agent reads to decide how to query the store. Say what a good query looks like for your labels here.
        store (Retriever): a filled retriever; this class never indexes.
        api_base (str|None): base URL of a self-hosted or proxied endpoint; None uses the provider's own.
        output_validation (bool): whether to check the predicted code against the classification system after each call and record the outcome on the prediction as `status`. Costs one dictionary lookup; turn it off only if you want the model's raw answer untouched.
        **generation_kwargs (Any): forwarded to `dspy.LM`, e.g. `temperature`, `max_tokens`, `top_p`, `seed`, `cache` or `num_retries`. Anything `dspy.LM` does not name itself is handed on to LiteLLM, so whatever your provider accepts can be set here.

    Attributes:
        classification_system (ClassificationSystem): the taxonomy the predicted code is
            validated against.
        output_code_key (str): the single output field whose name contains "code"; the field `status` is derived from.
        store (Retriever): the retriever behind the tool.
        agent (dspy.ReAct): the reasoning loop over the search tool.
        lm (dspy.LM): the language model this module pins for its own calls.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        signature: type[dspy.Signature],
        search_category_tool_doc: str,
        classification_system: ClassificationSystem,
        store: Retriever,
        api_base: str | None = None,
        output_validation: bool = True,
        **generation_kwargs,
    ) -> None:
        """
        Builds the LM and wraps the store's `search_category` into the agent's single tool.

        The signature is required to declare exactly one output field whose name contains
        "code"; that field is what `forward` validates.

        Note that this configures `dspy` globally as well as storing the LM on the instance, so
        constructing a second classifier with a different model changes the global default.
        `forward` pins its own LM, so already-constructed classifiers keep working.
        """
        super().__init__()

        assert model_name is not None, "Please specify the generator's model name"
        assert signature is not None, (
            "Signature cannot be None, please specify a signature"
        )
        assert sum("code" in f for f in signature.output_fields) == 1, (
            "Signature must contain exactly one output field that contains the string 'code', e.g. 'coicop_code', that indicates the classified code."
            f"Field in signature are currently: {signature.output_fields}"
        )

        self.signature = signature
        self.search_category_tool_doc = search_category_tool_doc

        self.lm = dspy.LM(
            api_key=api_key, api_base=api_base, model=model_name, **generation_kwargs
        )
        dspy.configure(lm=self.lm, track_usage=True)

        self.classification_system = classification_system
        self.store = store

        self.signature = self.signature

        self.agent = dspy.ReAct(
            self.signature,  # type: ignore
            tools=[
                dspy.Tool(
                    self.store.search_category,
                    name="search_category",
                    desc=self.search_category_tool_doc,
                )
            ],
        )

        self.output_validation = output_validation
        self.output_code_key = next(
            field for field in signature.output_fields if "code" in field
        )

    def _check_inputs(self, kwargs: dict[str, Any]) -> None:
        missing = set(self.signature.input_fields) - kwargs.keys()
        if missing:
            raise ValueError(f"Missing input fields: {sorted(missing)}")

    def _check_code(self, prediction: dspy.Prediction) -> dspy.Prediction:

        if not self.output_validation:
            prediction.status = "no_validation"
            return prediction

        predicted_code = prediction.get(self.output_code_key)

        prediction.status = (
            "valid_code"
            if self.classification_system.is_valid_code(code=predicted_code)
            else "invalid_code"
        )

        return prediction

    def forward(self, **kwargs: Any) -> dspy.Prediction:
        """
        Classify one item.

        The signature's input fields are checked against the keyword arguments first, so a
        misnamed field surfaces immediately instead of as an obscure failure once the
        trajectory is already running. The call is wrapped in a `dspy.context` that pins this
        module's own LM, which makes it safe to hold several classifiers with different models
        in one process.

        Parameters:
            **kwargs (Any): one keyword argument per input field of the signature.

        Returns:
            dspy.Prediction: the signature's output fields, the ReAct trajectory under `thought_{i}`, `tool_name_{i}`, `tool_args_{i}` and `observation_{i}`, and `status`.

        The `status` field says what became of the predicted code: `"valid_code"` if it is
        a code of the classification system, `"invalid_code"` if it is not (which covers a
        hallucinated code, a code written in the wrong notation, and an empty or missing
        answer alike), or `"no_validation"` when `output_validation` is off. The prediction
        is returned either way, so an unusable answer has to be filtered on rather than
        caught. When it is `"invalid_code"`, the trajectory is worth reading: it shows
        whether the agent ever saw a fitting candidate.

        Raises:
            ValueError: if an input field declared by the signature was not passed.
        """
        self._check_inputs(kwargs)

        with dspy.context(lm=self.lm, track_usage=True):
            prediction = self.agent(**kwargs)

        return self._check_code(prediction)

    async def aforward(self, **kwargs: Any) -> dspy.Prediction:
        """
        Async twin of forwards
        """
        self._check_inputs(kwargs)

        with dspy.context(lm=self.lm, track_usage=True):
            prediction = await self.agent.acall(**kwargs)

        return self._check_code(prediction)
