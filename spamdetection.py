# ============================================================
#  SPAM DETECTION — SMS / Email Classifier
#  Dataset : UCI SMS Spam Collection (via Kaggle)
#  Models  : Naive Bayes | SVM | Logistic Regression
#  Metrics : Accuracy, Confusion Matrix, Classification Report
# ============================================================

# ---------- 1. IMPORTS ----------
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)

import warnings
warnings.filterwarnings("ignore")


# ---------- 2. LOAD DATASET ----------
df = pd.read_csv("spam.csv", encoding="latin-1",
                 usecols=[0, 1],
                 names=["label", "message"],
                 header=0)

print("="*55)
print(" DATASET OVERVIEW")
print("="*55)
print(df.head())
print(f"\nShape : {df.shape}")
print(f"\nClass distribution:\n{df['label'].value_counts()}")


# ---------- 3. PREPROCESSING ----------
df["label_enc"] = df["label"].map({"ham": 0, "spam": 1})

X = df["message"]
y = df["label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print(f"\nTrain size : {X_train_tfidf.shape}")
print(f"Test  size : {X_test_tfidf.shape}")


# ---------- 4. TRAIN & EVALUATE ----------

models = {
    "Naive Bayes"        : MultinomialNB(),
    "SVM"                : LinearSVC(max_iter=1000),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = {}

def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    cm  = confusion_matrix(y_te, y_pred)
    print("\n" + "="*55)
    print(f"  {name}")
    print("="*55)
    print(f"  Accuracy : {acc*100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_te, y_pred, target_names=["Ham", "Spam"]))
    return acc, cm, model


cms = {}
for name, mdl in models.items():
    acc, cm, fitted = evaluate(name, mdl,
                               X_train_tfidf, X_test_tfidf,
                               y_train, y_test)
    results[name] = acc
    cms[name]     = cm
    models[name]  = fitted


# ---------- 5. VISUALISE ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Spam Detection — Model Comparison", fontsize=15, fontweight="bold")

names  = list(results.keys())
scores = [v * 100 for v in results.values()]
colors = ["#4C72B0", "#DD8452", "#55A868"]

bars = axes[0].bar(names, scores, color=colors, edgecolor="black", width=0.5)
axes[0].set_ylim(90, 100)
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_title("Accuracy Comparison")
for bar, score in zip(bars, scores):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.1,
                 f"{score:.2f}%", ha="center", va="bottom", fontsize=11)

best_model_name = max(results, key=results.get)
best_cm         = cms[best_model_name]

sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
            ax=axes[1])
axes[1].set_title(f"Confusion Matrix — {best_model_name} (Best)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("spam_results.png", dpi=150)
print("\n[✓] Plot saved as spam_results.png")


# ---------- 6. PREDICT ON CUSTOM MESSAGES ----------
best_fitted = models[best_model_name]

sample_messages = [
    "Congratulations! You've won a FREE iPhone. Click here now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your bank account is at risk. Verify now at http://fake.com",
    "Can you send me the notes from today's class?",
    "Win £1000 cash or a £2000 prize. Text WIN to 87121 now!",
]

print("\n" + "="*55)
print(f"  CUSTOM PREDICTIONS  ({best_model_name})")
print("="*55)

sample_tfidf = tfidf.transform(sample_messages)
preds        = best_fitted.predict(sample_tfidf)

for msg, pred in zip(sample_messages, preds):
    label = "SPAM" if pred == 1 else "HAM "
    print(f"  [{label}]  {msg[:65]}{'...' if len(msg)>65 else ''}")


# ---------- 7. SUMMARY ----------
print("\n" + "="*55)
print("  FINAL ACCURACY SUMMARY")
print("="*55)
for name, acc in results.items():
    star = " <- Best" if name == best_model_name else ""
    print(f"  {name:<22}: {acc*100:.2f}%{star}")
print("="*55)
print("\n[✓] Done! Check spam_results.png for the visual output.")