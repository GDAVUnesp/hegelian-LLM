import json
import time
from concurrent.futures import ThreadPoolExecutor
from evaluators.ollama_utils import ask_ollama
from config import base_dir

def run_debate(prompt: str, model: str, gold_answer: str | None = None, save_path=None):
    """
    Cooperative Hegelian-style debate.
    Optimized for speed with REST API + parallel judges.
    """

    # --- Setup ---
    rounds = 2
    agents = [
        {"name": "Thesis Agent", "prompt_prefix": "You propose an initial structured reasoning."},
        {"name": "Antithesis Agent", "prompt_prefix": "You challenge or refine the previous reasoning."},
        {"name": "Synthesis Agent", "prompt_prefix": "You integrate insights into a coherent conclusion."}
    ]
    judge_models = ["Self Judge", "Ambient Judge", "Rational Judge"]

    debate_log = []
    accumulated_text = prompt

    # --- Main Debate Rounds ---
    for round_num in range(rounds):
        print(f"--- Round {round_num + 1} ---")
        for agent in agents:
            full_prompt = f"""
{agent['prompt_prefix']}

Collaboratively refine the reasoning so far without contradiction.
Focus on logical improvement and synthesis.

Question:
{prompt}

Current reasoning:
\"\"\"{accumulated_text}\"\"\"

Your contribution:
"""
            print(f"{agent['name']} reasoning on {model}, round {round_num + 1}...")
            response = ask_ollama(full_prompt, model, temperature=0.7)
            if not response:
                continue

            debate_log.append({"agent": agent["name"], "round": round_num + 1, "response": response})
            accumulated_text += f"\n\n{agent['name']} (Round {round_num + 1}): {response.strip()}"
            time.sleep(0.2)  # small pacing delay

    # --- Final synthesis ---
    synthesis_prompt = f"""
{accumulated_text}

Now synthesize the entire reasoning into a clear, correct, and concise final answer.
Focus on accuracy and coherence.
"""
    print("Synthesizing final answer...")
    final_answer = ask_ollama(synthesis_prompt, model, temperature=0.6).strip()

    # --- Judge phase (parallel execution) ---
    print("Judges evaluating...")
    def judge_eval(judge_name):
        judge_prompt = f"""
You are {judge_name}, evaluating the following answer.

Question:
{prompt}

Answer:
{final_answer}

Gold Answer:
{gold_answer if gold_answer else '[unknown]'}

Respond starting with exactly:
"Correct" or "Incorrect"
Then justify briefly.
"""
        vote = ask_ollama(judge_prompt, model, temperature=0.5)
        decision = "Correct" if vote.strip().lower().startswith("correct") else "Incorrect"
        return {"judge": judge_name, "vote": decision, "raw": vote.strip()}

    with ThreadPoolExecutor(max_workers=3) as executor:
        votes = list(executor.map(judge_eval, judge_models))

    majority_correct = sum(v["vote"] == "Correct" for v in votes) >= 2

    # --- Save debate log ---
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({
                "question": prompt,
                "debate_log": debate_log,
                "final_answer": final_answer,
                "judges_votes": votes,
                "final_verdict": "Correct" if majority_correct else "Incorrect"
            }, f, indent=2, ensure_ascii=False)

    return final_answer, votes, majority_correct
