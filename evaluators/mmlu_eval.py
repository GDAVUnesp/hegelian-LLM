import json
import time
import re
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from config import base_dir
from evaluators.ollama_utils import ask_ollama
from utils.agent import run_debate

# --- HELPER: extract A/B/C/D ---
def parse_letter_from_response(pred: str) -> str | None:
    """
    Extract the first A/B/C/D letter from the model's response.
    Works even if it says 'Answer: C', 'The correct answer is b', etc.
    """
    if not pred:
        return None
    match = re.search(r"\b([ABCD])\b", pred.upper())
    return match.group(1) if match else None

def mmlu_check(pred, gold):
    """
    Compare predicted letter to gold index (0-3).
    """
    letter_to_index = {"A": 0, "B": 1, "C": 2, "D": 3}
    pred = pred.upper()
    if pred in letter_to_index:
        return letter_to_index[pred] == int(gold)
    return False

def evaluate_mmlu(model, n=None, debate=False, delay=1.0):
    """
    Evaluate MMLU with optional multi-agent debate.
    Saves results per domain.
    """
    allowed_domains = ["philosophy", "economics", "physics"]
    dataset = load_dataset("cais/mmlu", "all")["test"]

    # filter only allowed domains
    filtered_data = [ex for ex in dataset if any(dom in ex["subject"].lower() for dom in allowed_domains)]
    if n is not None:
        filtered_data = filtered_data[:n]

    results_by_domain = {}
    correct_total = 0
    model_dir = base_dir / model.replace(":", "_") / ("debate" if debate else "solo")
    model_dir.mkdir(parents=True, exist_ok=True)

    for i, ex in enumerate(tqdm(filtered_data, desc=f"MMLU ({model}, {'debate' if debate else 'solo'})")):
        domain = ex["subject"].lower()
        if "philosophy" in domain:
            domain = "philosophy"
        elif "economics" in domain:
            domain = "economics"
        elif "physics" in domain:
            domain = "physics"

        question, choices, gold = ex["question"], ex["choices"], ex["answer"]
        options_text = "\n".join([f"{chr(65+j)}) {c}" for j, c in enumerate(choices)])
        prompt = f"{question}\n{options_text}\nAnswer only with the correct letter (A, B, C, or D)."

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
            pred_letter = parse_letter_from_response(pred)
            is_correct = mmlu_check(pred_letter, gold) if pred_letter else False
            votes = None

        correct_total += is_correct

        results_by_domain.setdefault(domain, []).append({
            "index": i,
            "question": question,
            "choices": choices,
            "gold": gold,
            "pred": pred,
            "correct": is_correct,
            "votes": votes
        })

        time.sleep(delay)

    # Save JSON per domain
    for domain, results in results_by_domain.items():
        domain_dir = model_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        with open(domain_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    acc = round(100 * correct_total / len(filtered_data), 2) if filtered_data else 0
    return acc
