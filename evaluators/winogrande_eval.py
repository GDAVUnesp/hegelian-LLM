from utils.agent import run_debate
from evaluators.ollama_utils import ask_ollama
from config import base_dir
import json
from tqdm import tqdm
from datasets import load_dataset

def evaluate_winogrande(model, n=None, debate=False):
    data = load_dataset("winogrande", "winogrande_xl")["test"]
    if n is not None:
        data = data.select(range(n))

    results, correct = [], 0
    mode = "debate" if debate else "solo"
    model_dir = base_dir / f"{model.replace(':', '_')}_{mode}"
    model_dir.mkdir(parents=True, exist_ok=True)

    for i, ex in enumerate(tqdm(data, desc=f"Winogrande ({model}, {mode})")):
        question, options, gold = ex["sentence"], [ex["option1"], ex["option2"]], ex["answer"]
        prompt = f"Resolve the sentence correctly:\n\n{question}\nOptions: {options}"

        if debate:
            pred, votes, majority_correct = run_debate(
                prompt,
                model,
                gold_answer=gold,
                save_path=model_dir / f"debate_{i}.json"
            )
            is_correct = majority_correct
        else:
            pred = ask_ollama(prompt, model)
            is_correct = str(pred).strip().lower() == str(gold).lower()

        correct += is_correct
        results.append({
            "index": i,
            "question": question,
            "options": options,
            "gold": gold,
            "pred": pred,
            "correct": is_correct,
            "votes": votes if debate else None
        })

    acc = round(100 * correct / len(results), 2) if results else 0
    with open(model_dir / "winogrande_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return acc
