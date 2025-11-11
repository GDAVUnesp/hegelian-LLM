from utils.agent import run_debate
from evaluators.ollama_utils import ask_ollama
from config import base_dir
import json
import re
from tqdm import tqdm
from datasets import load_dataset

def evaluate_gsm8k(model, n=None, debate=False):
    data = load_dataset("openai/gsm8k", "main")["test"]
    if n is not None:
        data = data.select(range(n))

    results, correct = [], 0
    mode = "debate" if debate else "solo"
    model_dir = base_dir / f"{model.replace(':', '_')}_{mode}"
    model_dir.mkdir(parents=True, exist_ok=True)

    for i, ex in enumerate(tqdm(data, desc=f"GSM8K ({model}, {mode})")):
        question, gold = ex["question"], ex["answer"]
        prompt = f"Solve step by step and provide only the final number.\n\nQuestion: {question}"

        if debate:
            pred, votes, majority_correct = run_debate(
                prompt,
                model,
                gold_answer=gold,
                save_path=model_dir / f"debate_{i}.json"
            )
            is_correct = majority_correct  # majority voting
        else:
            pred = ask_ollama(prompt, model)
            pred_num = re.findall(r"-?\d+\.?\d*", pred)
            is_correct = bool(pred_num and pred_num[-1] in gold)

        correct += is_correct
        results.append({
            "index": i,
            "question": question,
            "gold": gold,
            "pred": pred,
            "correct": is_correct,
            "votes": votes if debate else None  # store votes only if debate
        })

    acc = round(100 * correct / len(results), 2) if results else 0
    with open(model_dir / "gsm8k_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return acc
