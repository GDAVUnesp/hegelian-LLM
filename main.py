import pandas as pd
import time
from config import base_dir
from evaluators.gsm8k_eval import evaluate_gsm8k
from evaluators.winogrande_eval import evaluate_winogrande
from evaluators.mmlu_eval import evaluate_mmlu
from evaluators.ollama_utils import preload_model, restart_ollama_service
from utils.agent import run_debate
from graphs.graphs import generate_summary_graph

def evaluate_all_models(models, n=None, use_debate=False):
    summary = []
        

    for model in models:
        print(f"\nEvaluating model: {model}")
        restart_ollama_service()
        time.sleep(0.5)
        preload_model(model)
        time.sleep(0.5)
        mode = "Debate" if use_debate else "Solo"
        gsm8k_acc = evaluate_gsm8k(model, n, use_debate)

        restart_ollama_service()
        time.sleep(0.5)
        preload_model(model)
        time.sleep(0.5)
        mmlu_acc = evaluate_mmlu(model, n, use_debate)

        #restart_ollama_service()    #winogrande dataset
        #time.sleep(3)
        #preload_model(model)
        #time.sleep(3)
        #wino_acc = evaluate_winogrande(model, n, use_debate)

        summary.extend([
            {"Model": model, "Dataset": "GSM8K", "Accuracy (%)": gsm8k_acc},
            {"Model": model, "Dataset": "MMLU", "Accuracy (%)": mmlu_acc},
            #{"Model": model, "Dataset": "Winogrande", "Accuracy (%)": wino_acc}, #winogrande dataset
        ])

        #model_dir = base_dir / model.replace(":", "_")
        model_dir = base_dir / f"{model.replace(':', '_')}_{mode}"
        model_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "GSM8K (%)": gsm8k_acc,
            "MMLU (%)": mmlu_acc
            #"Winogrande (%)": wino_acc
        }]).to_csv(model_dir / "summary.csv", index=False)

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(base_dir / "overall_summary.csv", index=False)
    print("\nOverall results:")
    print(df_summary.pivot(index='Model', columns='Dataset', values='Accuracy (%)').to_markdown())

    generate_summary_graph(df_summary)

if __name__ == "__main__":
    models = ["llama2:13b"]
    #models = ["gemma3:12b", "mistral-nemo:12b", "llama2:13b"]
    #models = ["gemma3:12b", "phi3:3.8b", "llama3.1:8b", "mistral:7b", "phi3:14b"]
    #models = ["gemma3:12b"]
    #models = ["gemma3:12b", "mistral:7b", "llama3.1:8b"]
    evaluate_all_models(models, n=None, use_debate=True) #none to execute the entire dataset (MMLU ONLY PHILOSOPHY, PHYSICS AND ECONOMICS)


    #single model
    #evaluate_all_models(models, n=10, use_debate=False)
    #multi-agent debate
    #evaluate_all_models(models, n=10, use_debate=True)
