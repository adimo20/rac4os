import json
import os
from argparse import ArgumentParser

import dspy
import litellm

from rac4os._vector_database.vector_store import VectorStore
from rac4os.agents.RAG.RAGAgent import RAGAgent
from rac4os.classification_system.registry import get_classification_system
from rac4os.rag.RAG import QueryRephraser, RRR_RAGChainOfThought


def to_dataset(result):
    """Turn a dspy EvaluationResult into a JSON-serializable dataset.

    `result.results` holds one (example, prediction, score) tuple per row.
    Example and Prediction objects are not JSON-serializable themselves,
    so each is converted with .toDict().
    """
    rows = []
    for example, prediction, score in result.results:
        rows.append(
            {
                "example": example.toDict(),
                "prediction": prediction.toDict() if prediction is not None else None,
                "score": score,
            }
        )
    return {"score": result.score, "results": rows}


def save_dataset(result, filename):
    os.makedirs(args.output_folder, exist_ok=True)
    path = os.path.join(args.output_folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_dataset(result), f, indent=4, ensure_ascii=False, default=str)
    print(f"Saved {len(result.results)} rows (score {result.score}) to {path}")


parser = ArgumentParser()
parser.add_argument(
    "--model_name",
    type=str,
    help="lightllm compatible model id for the llm, need to specify model name and inference probvider",
)
parser.add_argument(
    "--api_key",
    type=str,
    default=None,
    help="api key for your inference provider if needed",
)
parser.add_argument(
    "--ollama_url",
    type=str,
    help="url to the internal ollama service if possible otherwise use different embedding approach",
)
parser.add_argument(
    "--eval_file",
    type=str,
    help="absolute path to the evaluation dataset",
)
parser.add_argument(
    "--output_folder",
    type=str,
    help="absolute path to the output folder for results dataset",
)

args = parser.parse_args()

with open(
    args.eval_file,
    "r",
    encoding="utf-8",
) as f:
    dataset = json.loads(f.read())

rrr_dataset = [
    dspy.Example({"query": ex["name"], "k": 10, "coicop_code": ex["code"]}).with_inputs(
        "query", "k"
    )
    for ex in dataset
]

rag_agent_dataset = [
    dspy.Example({"input_expense": ex["name"], "coicop_code": ex["code"]}).with_inputs(
        "input_expense"
    )
    for ex in dataset
]

coicop = get_classification_system("COICOP_2018")


store = VectorStore(
    collection_name="COICOP_embedded",
    chromadb_path="./chroma",
    embedding_function_type="ollama",
    url=args.ollama_url,
    model_name="qwen3-embedding:0.6b",
)

rephraser = QueryRephraser(
    lm=dspy.LM(api_key=args.api_key, model=args.model_name, temperature=0),
    classification_name="COICOP_2018",
)

rrr = RRR_RAGChainOfThought(
    rephraser,
    classification_name="COICOP_2018",
    api_key=args.api_key,
    model_name=args.model_name,
    store=store,
    temperature=0,
)

rag_agent = RAGAgent(
    classification_name="COICOP_2018",
    api_key=args.api_key,
    model_name=args.model_name,
    store=store,
    temperature=0,
)


def metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    gold = example.coicop_code.strip() if example.coicop_code is not None else None
    if gold is None:
        return 0
    pred = prediction.coicop_code.strip() if example.coicop_code is not None else None
    if gold is None:
        return 0
    return int(gold == pred)


evaluate_rrr = dspy.Evaluate(
    devset=rrr_dataset,
    metric=metric,
    display_progress=True,
    max_errors=25,
    num_threads=8,
    provide_traceback=True,
)

evaluate_agent = dspy.Evaluate(
    devset=rag_agent_dataset,
    metric=metric,
    display_progress=True,
    max_errors=25,
    num_threads=16,
    provide_traceback=True,
)

print(f"rrr{args.model_name.split('/')[2]}.json")
results_rrr = evaluate_rrr(rrr)

save_dataset(results_rrr, f"rrr/rrr{args.model_name.split('/')[2]}.json")

results_agent = evaluate_agent(rag_agent)

save_dataset(results_agent, f"rag_agent/agent{args.model_name.split('/')[2]}.json")
