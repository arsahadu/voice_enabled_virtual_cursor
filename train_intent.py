# train_intent_sbert.py
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import time

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # small + multilingual
CLASSIFIER_PATH = "intent_clf.joblib"
LABEL_ENCODER_PATH = "label_encoder.joblib"

# 1) Load dataset
print("📂 Loading dataset...")
df = pd.read_csv("commands.csv", encoding="utf-8")
df = df.dropna(subset=["command", "intent"])
X = df["command"].astype(str).tolist()
y = df["intent"].astype(str).tolist()

print(f"✅ Loaded {len(df)} samples with {df['intent'].nunique()} unique intents.")

# 2) Encode labels
print("🔢 Encoding labels...")
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"✅ Encoded {len(le.classes_)} classes: {list(le.classes_)}")

# 3) Split
print("✂️ Splitting train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.12, random_state=42, stratify=y_enc
)
print(f"✅ Train size: {len(X_train)} | Test size: {len(X_test)}")

# 4) Sentence-BERT embedder
print(f"🧠 Loading SBERT model: {MODEL_NAME}")
embedder = SentenceTransformer(MODEL_NAME)

# 5) Compute embeddings (with progress bar)
def embed_texts(texts, stage=""):
    print(f"🔄 Embedding {len(texts)} texts for {stage}...")
    start = time.time()
    emb = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print(f"✅ Done embedding {stage} in {time.time()-start:.2f}s")
    return emb

X_train_emb = embed_texts(X_train, "train")
X_test_emb  = embed_texts(X_test, "test")

# 6) Train classifier
print("🚀 Training Logistic Regression classifier...")
clf = LogisticRegression(max_iter=2000, multi_class="multinomial", verbose=1)
clf.fit(X_train_emb, y_train)
print("✅ Classifier training complete.")

# 7) Evaluate
print("📊 Evaluating on test set...")
y_pred = clf.predict(X_test_emb)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc:.4f}")
print("\nDetailed Report:\n")
from sklearn.utils.multiclass import unique_labels

# Only keep labels that are actually in y_test
labels_in_test = unique_labels(y_test)

print(classification_report(
    y_test,
    y_pred,
    labels=labels_in_test,
    target_names=le.inverse_transform(labels_in_test)
))


# 8) Save model + encoder
print("💾 Saving model and label encoder...")
joblib.dump(clf, CLASSIFIER_PATH)
joblib.dump(le, LABEL_ENCODER_PATH)
print(f"✅ Saved classifier -> {CLASSIFIER_PATH}")
print(f"✅ Saved label encoder -> {LABEL_ENCODER_PATH}")
