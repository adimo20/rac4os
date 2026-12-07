# Installation

We recommend **Python 3.12+**.

## Install with pip

```bash
pip install rac4os
```

The core install covers only parsing and navigating taxonomies. Its dependencies are
`pandas`, `openpyxl` and `dspy`.

The supported version ranges are declared in
[`pyproject.toml`](https://github.com/adimo20/rac4os/blob/master/pyproject.toml) and are
not repeated here, so they cannot fall out of step with what is actually installed. The
`dspy` range is the one worth reading before you pin anything: `rac4os` is a thin layer
over it, and its internals have changed between minor releases. Both ends of every range
— oldest allowed and newest allowed — are installed and tested on every push.

To install the current state of `master` rather than the latest release, point pip at
the repository instead. The same form works with any extra below, by putting the extra
before the `@`:

```bash
pip install "rac4os @ git+https://github.com/adimo20/rac4os.git"
```

## Install with an embedding backend

The retrieval-based approaches ([linear RAG](../linear-rag/usage.md),
[Rephrase-Retrieve-Respond](../linear-rag/rrr.md), [agentic RAG](../agentic-rag/usage.md))
additionally need a vector-store backend, which is available as an optional extra. Each
extra installs `chromadb` together with one embedding backend. The extras are kept
separate because the embedding backends' dependencies are large — install the one you
will use:

=== "Local"

    Embeddings are computed in-process by `sentence-transformers`. No server, no key —
    the largest download, and the one that works offline.

    ```bash
    pip install "rac4os[local]"
    ```

=== "Ollama"

    Embeddings are computed by a self-hosted Ollama server you point the store at with
    `url`. Keeps the model off your machine without sending data to a vendor.

    ```bash
    pip install "rac4os[ollama]"
    ```

=== "Hosted API"

    Embeddings are computed by a vendor's API: OpenAI (or openai compatible embeddings endpoint), the HuggingFace Inference API,
    Mistral or Gemini. 

    ```bash
    pip install "rac4os[openai]"
    pip install "rac4os[huggingface]"
    pip install "rac4os[mistral]"
    pip install "rac4os[gemini]"
    ```

| Extra         | `embedding_function_type` | Embeddings computed         |
| ------------- | ------------------------- | --------------------------- |
| `local`       | `"sentence_transformers"` | in-process, on your machine |
| `ollama`      | `"ollama"`                | by a server you host        |
| `openai`      | `"openai"`                | by the hosted API           |
| `huggingface` | `"huggingface"`           | by the HF Inference API     |
| `mistral`     | `"mistral"`               | by the hosted API           |
| `gemini`      | `"gemini"`                | by the hosted API           |

`rac4os[huggingface]` installs only `chromadb`: that backend calls the Inference API
over HTTP and needs no client library of its own.

!!! tip

    The extra and the backend have to match. Constructing a `VectorStore` with
    `embedding_function_type="ollama"` without `rac4os[ollama]` installed raises an
    `ImportError` naming the extra to install.

Installing more than one extra is fine; they differ only in the embedding library they
pull in, and the backend is chosen per store at runtime.

## Editable install

To work on the package itself:

```bash
git clone https://github.com/adimo20/rac4os.git
```

```bash
pip install -e ".[local]"
```

## The language model

`rac4os` does not install or host a language model. The classifiers construct a
`dspy.LM` from the `model_name`, `api_key` and optional `api_base` you pass them, so any
provider reachable through [LiteLLM](https://docs.litellm.ai/docs/providers) model
strings works — a hosted API, a self-hosted endpoint, or a local server:

```python
classifier = SomeClassifier(
    classification_name="SPEND_2026",   # base classes take classification_system=cs
    model_name="openai/gpt-4o-mini",   # provider/model
    api_key="...",
    api_base=None,                      # set for a self-hosted or compatible endpoint
    ...
)
```

Nothing is sent anywhere until you call a classifier.

### Generation settings

The retrieval-based classifiers take any further keyword argument as
`**generation_kwargs` and forward it to `dspy.LM`, so the decoding parameters are set
where you build the classifier rather than through a separate LM object:

```python
classifier = SomeClassifier(
    classification_name="SPEND_2026",   # base classes take classification_system=cs
    model_name="openai/gpt-4o-mini",
    api_key="...",
    temperature=0.0,     # reproducible coding decisions
    max_tokens=2000,     # headroom for reasoning plus the answer
    cache=False,         # dspy caches identical calls by default
    num_retries=3,       # retries on 429 and 5xx, dspy's default
    seed=42,             # if your provider honours it
)
```

`temperature` and `max_tokens` are the two that matter for classification. `dspy.LM`
leaves both at `None` unless you set them, which means the provider's own defaults
apply — so if you want coding decisions to be reproducible, set `temperature=0.0`
yourself rather than assuming it. Give `max_tokens` enough room for the reasoning as
well as the answer: a chain of thought that is cut off mid-sentence costs a call and
returns nothing usable, and an agent that runs many steps needs considerably more.

Anything `dspy.LM` does not name itself — `top_p`, `stop`, `reasoning_effort`, a
provider-specific flag — is handed on to LiteLLM, so whatever your provider accepts can
be set the same way. An argument your provider does not recognise fails at the first
call, not at construction.

!!! note

    This applies to the two retrieval-based classifiers, `BaseRAGCoT` and `BaseRAGAgent`,
    and to everything built on them, including `RAGChainOfThought`, `RAGAgent` and
    `RRR_RAGChainOfThought`, which forward their keyword arguments down. The hierarchy
    traversal agent does not take generation settings; it builds its `dspy.LM` from
    `model_name`, `api_key` and `api_base` alone.

