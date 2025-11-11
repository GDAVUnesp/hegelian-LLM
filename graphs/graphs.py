import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import base_dir

def generate_summary_graph(summary_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    df_pivot = summary_df.pivot(index='Model', columns='Dataset', values='Accuracy (%)').fillna(0)
    datasets = df_pivot.columns
    models = df_pivot.index
    x = np.arange(len(models))
    width = 0.25

    for i, dataset in enumerate(datasets):
        ax.bar(x + i * width, df_pivot[dataset], width=width, label=dataset)

    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Across Datasets")
    ax.set_xticks(x + width * (len(datasets) - 1) / 2)
    ax.set_xticklabels(models, rotation=45)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis='y')

    graph_path = base_dir / "summary_graph.png"
    plt.savefig(graph_path)
    plt.close()
    print(f"Graph saved at {graph_path}")
