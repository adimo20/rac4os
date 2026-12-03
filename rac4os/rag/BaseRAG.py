import json

import dspy

from rac4os.classification_system.BaseClassificationSystem import ClassificationSystem

from .._vector_database.Retriever import Retriever


class BaseRAGCoT(dspy.Module):
    """
    Classifies an item by retrieving once and reasoning once.

    The item is embedded, the k nearest categories are pulled from the retriever,
    serialised to JSON and placed in the signature's context field next to the item, and a
    `dspy.ChainOfThought` picks one of them. One retrieval call and one model call per
    item, which makes it the cheapest of the three approaches and the one to try first.

    Its structural weakness is worth knowing before you choose it: retrieval happens once,
    on the raw item, before any reasoning. If the correct category is not among the k
    retrieved, no amount of generator quality recovers it. The retriever's accuracy at k is
    therefore a ceiling on the whole pipeline, and measuring it on its own tells you
    whether you have a retrieval problem or a generation problem.

    The classification system is passed in even though the linear pipeline never
    traverses it: it is what the predicted code is validated against, and having it here
    means one taxonomy object can be shared by every approach instead of each loading
    its own.

    Parameters:
        classification_system (ClassificationSystem): the taxonomy to classify against, built by you or resolved from a dataset name with `get_classification_system`. Only the flat interface is used, so a `ClassificationSystem` is enough; a `HierarchicalClassificationSystem` is accepted and is what a registered dataset resolves to.
        api_key (str): credential for the LM provider.
        model_name (str): LiteLLM model identifier, e.g. "openai/gpt-4o-mini".
        signature (type[dspy.Signature]): the I/O contract; its docstring is the system
            prompt. Exactly one output field name must contain "code", which is the field
            the predicted code is read from.
        query_field (str): name of the signature input field that holds the item.
        context_field (str): name of the signature input field that holds the candidate list.
        store (Retriever): a filled retriever; this class never indexes.
        api_base (str|None): base URL of a self-hosted or proxied endpoint; None uses the provider's own.
        output_validation (bool): whether to check the predicted code against the classification system after each call and record the outcome on the prediction as `status`. Costs one dictionary lookup; turn it off only if you want the model's raw answer untouched.
        **generation_kwargs (Any): forwarded to `dspy.LM`, e.g. `temperature`, `max_tokens`, `top_p`, `seed`, `cache` or `num_retries`. Anything `dspy.LM` does not name itself is handed on to LiteLLM, so whatever your provider accepts can be set here.

    Attributes:
        classification_system (ClassificationSystem): the taxonomy, also used to validate
            the predicted code.
        output_code_key (str): the single output field whose name contains "code"; the field `status` is derived from.
        store (Retriever): the retriever the candidates come from.
        CoT (dspy.ChainOfThought): the generation step.
        lm (dspy.LM): the language model configured for this module.
    """

    def __init__(
        self,
        classification_system: ClassificationSystem,
        api_key: str,
        model_name: str,
        signature: type[dspy.Signature],
        query_field: str,
        context_field: str,
        store: Retriever,
        api_base: str | None = None,
        output_validation: bool = True,
        **generation_kwargs,
    ) -> None:
        """
        Builds the LM, loads the classification system and the chain-of-thought step.

        `query_field` and `context_field` are asserted against the signature's declared input
        fields, and the signature is required to declare exactly one output field whose name
        contains "code", so a name that does not exist fails here rather than at the first
        call.

        Unlike the agentic classifiers, `forward` does not pin an LM per call: this module
        relies on the global `dspy.configure` made here. If you run several classifiers with
        different models in one process, construct each one immediately before use.
        """
        assert model_name is not None
        assert query_field is not None
        assert context_field is not None
        assert query_field in list(signature.input_fields.keys())
        assert context_field in list(signature.input_fields.keys())
        assert sum("code" in f for f in signature.output_fields) == 1, (
            "Signature must contain exactly one output field that contains the string 'code', e.g. 'coicop_code', that indicates the classified code."
            f"Field in signature are currently: {signature.output_fields}"
        )

        self.signature: type[dspy.Signature] = signature
        self.query_field = query_field
        self.context_field = context_field

        self.lm = dspy.LM(
            api_key=api_key, api_base=api_base, model=model_name, **generation_kwargs
        )
        dspy.configure(lm=self.lm, track_usage=True)

        self.classification_system = classification_system

        self.store = store

        self.CoT = dspy.ChainOfThought(
            signature=self.signature  # type: ignore
        )

        self.output_validation = output_validation
        self.output_code_key = next(
            field for field in self.signature.output_fields if "code" in field
        )

    def forward(self, query: str, k: int, where: dict | None = None) -> dspy.Prediction:
        """
        Retrieve candidates for one item and classify it over them.

        Parameters:
            query (str): the item to classify, used both as the retrieval query and as the item the generator sees.
            k (int): how many candidates to retrieve. Raising it makes the correct category more likely to be present and gives the model more chances to pick a wrong one, and it spends context that competes with how richly each candidate is described.
            where (dict|None): metadata filter passed straight to the store, e.g. `{"level": 3}` to retrieve only one level. Matches the metadata as your loader emitted it, so a level that left the loader as a string has to be filtered as one.

        Returns:
            dspy.Prediction: the signature's output fields, `reasoning` from the chain of thought, and `status`.

        The `status` field says what became of the predicted code: `"valid_code"` if it is
        a code of the classification system, `"invalid_code"` if it is not (which covers a
        hallucinated code, a code written in the wrong notation, and an empty or missing
        answer alike), or `"no_validation"` when `output_validation` is off. The prediction
        is returned either way, so an unusable answer has to be filtered on rather than
        caught.
        """
        retrieved_context = self.store.search_category(query, k, where=where)
        retrieved_context_str = json.dumps(
            retrieved_context, indent=4, ensure_ascii=False
        )

        prediction = self.CoT(
            **{
                self.query_field: query,
                self.context_field: retrieved_context_str,
            }
        )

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
