import os
import re
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

def preprocess_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:k|lakh|lac|m|million)?\b", " <AMOUNT> ", text)
    text = re.sub(r"[^a-z0-9<>\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_vectorizer():
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True))
    ])

def train_and_evaluate(
    train_path=None,
    test_path=None,
    model_dir=None,
    plot_dir=None
):
    base = os.path.dirname(os.path.abspath(__file__))
    train_path = train_path or os.path.join(base, "data", "cashpulse_chatbot_train.csv")
    test_path = test_path or os.path.join(base, "data", "cashpulse_chatbot_test_unseen.csv")
    model_dir = model_dir or os.path.join(base, "models")
    plot_dir = plot_dir or os.path.join(base, "plots")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    X_train = df_train["text"].apply(preprocess_text)
    y_train = df_train["intent"]
    X_test = df_test["text"].apply(preprocess_text)
    y_test = df_test["intent"]

    models = {
        "LogisticRegression": Pipeline([
            ("vec", build_vectorizer()),
            ("clf", LogisticRegression(max_iter=1000, C=4.0))
        ]),
        "LinearSVC_Calibrated": Pipeline([
            ("vec", build_vectorizer()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3))
        ]),
        "ComplementNB": Pipeline([
            ("vec", build_vectorizer()),
            ("clf", ComplementNB(alpha=0.5))
        ]),
        "RandomForest": Pipeline([
            ("vec", build_vectorizer()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
        ]),
        "MLP_NeuralNet": Pipeline([
            ("vec", build_vectorizer()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=30, random_state=42, early_stopping=True))
        ])
    }

    results = {}
    best_name, best_f1, best_pipe = None, -1.0, None

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, preds, average="weighted", zero_division=0)
        results[name] = {
            "unseen_test_accuracy": round(acc * 100, 2),
            "macro_precision": round(prec_m * 100, 2),
            "macro_recall": round(rec_m * 100, 2),
            "macro_f1": round(f1_m * 100, 2),
            "weighted_f1": round(f1_w * 100, 2)
        }
        if f1_w > best_f1:
            best_f1, best_name, best_pipe = f1_w, name, pipe

    joblib.dump(best_pipe, os.path.join(model_dir, "chatbot_intent_model.joblib"))

    best_preds = best_pipe.predict(X_test)
    labels = sorted(y_train.unique().tolist())
    cls_report = classification_report(y_test, best_preds, labels=labels, output_dict=True)

    # Plot 1: Model Comparison
    names = list(results.keys())
    accs = [results[n]["unseen_test_accuracy"] for n in names]
    f1s = [results[n]["weighted_f1"] for n in names]
    precs = [results[n]["macro_precision"] for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2))
    b1 = ax.bar(x - w, accs, w, label="Unseen Test Accuracy (%)", color="#4f46e5")
    b2 = ax.bar(x, f1s, w, label="Weighted F1-Score (%)", color="#16a34a")
    b3 = ax.bar(x + w, precs, w, label="Macro Precision (%)", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylim(60, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("CashPulse AI Chatbot v2 — 15-Intent Unseen Holdout Evaluation", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "chatbot_model_comparison.png"), dpi=150)
    plt.close()

    # Plot 2: Confusion Matrix
    cm = confusion_matrix(y_test, best_preds, labels=labels)
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "#0f172a", fontsize=8, fontweight="bold")
    ax.set_title(f"Chatbot v2 Confusion Matrix — {best_name} (Unseen Acc: {results[best_name]['unseen_test_accuracy']}%)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("Actual Intent")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "chatbot_confusion_matrix.png"), dpi=150)
    plt.close()

    summary = {
        "dataset_info": {
            "train_samples": int(len(df_train)),
            "unseen_test_samples": int(len(df_test)),
            "num_intents": int(len(labels)),
            "intents": labels,
            "languages": ["English", "Roman Urdu"]
        },
        "best_model": best_name,
        "model_comparison": results,
        "best_model_per_intent_f1": {
            lbl: round(cls_report[lbl]["f1-score"] * 100, 2) for lbl in labels
        }
    }
    with open(os.path.join(model_dir, "chatbot_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    train_and_evaluate()
