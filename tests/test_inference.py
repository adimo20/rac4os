"""parallel_inference: the dspy.Parallel wrapper, without calling an LLM."""

import dspy
import pytest

from rac4os.inference import parallel_inference


class Echo(dspy.Module):
    """Stands in for a classifier: returns the query, never touches the network."""

    def forward(self, query: str) -> dspy.Prediction:
        return dspy.Prediction(code=query.upper())


INPUTS = [{"query": q} for q in ["a", "b", "c"]]


def test_results_are_index_aligned_with_inputs():
    results = parallel_inference(Echo(), INPUTS, num_threads=2, disable_progress_bar=True)
    assert [r.code for r in results] == ["A", "B", "C"]


def test_a_failed_item_is_none_in_its_own_position():
    """dspy.Parallel reports a failure as None rather than raising, and the list
    stays the length of the inputs, so results[i] always belongs to inputs[i]."""

    class Flaky(dspy.Module):
        def forward(self, query: str) -> dspy.Prediction:
            if query == "b":
                raise RuntimeError("boom")
            return dspy.Prediction(code=query.upper())

    results = parallel_inference(
        Flaky(), INPUTS, num_threads=2,
        max_errors=len(INPUTS) + 1,          # do not cancel the run over one failure
        disable_progress_bar=True,
    )
    assert len(results) == len(INPUTS)
    assert [i for i, r in enumerate(results) if r is None] == [1]


def test_unknown_kwarg_names_the_argument_and_the_dspy_version():
    """Which kwargs dspy.Parallel accepts depends on the installed dspy, so the
    error has to say so — otherwise it surfaces as a TypeError from dspy itself."""
    with pytest.raises(TypeError) as exc:
        parallel_inference(Echo(), INPUTS, definitely_not_a_parallel_arg=1)

    message = str(exc.value)
    assert "parallel_inference" in message
    assert "definitely_not_a_parallel_arg" in message
    assert dspy.__version__ in message
    assert "num_threads" in message          # lists what IS accepted


def test_known_kwargs_are_forwarded():
    """max_errors exists in every supported dspy, so it must pass the check."""
    results = parallel_inference(
        Echo(), INPUTS, num_threads=1, max_errors=99, disable_progress_bar=True
    )
    assert len(results) == len(INPUTS)
