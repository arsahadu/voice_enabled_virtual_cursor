
import random
import time
from collections import defaultdict
import os
import requests

import numpy as np
import torch
import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# -------------------------
# Config
# -------------------------
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5
TRAIN_EPOCHS = 1
TRAIN_BATCH_SIZE = 8
LR = 2e-5

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# -------------------------
# 1) Load dataset parts
# -------------------------
print("Loading dataset splits...")
corpus = load_dataset("vidore/esg_reports_v2", name="corpus", split="test")
docs = load_dataset("vidore/esg_reports_v2", name="docs", split="test")
queries = load_dataset("vidore/esg_reports_v2", name="queries", split="test")
qrels = load_dataset("vidore/esg_reports_v2", name="qrels", split="test")

print(f"Sizes → Corpus: {len(corpus)} | Docs: {len(docs)} | Queries: {len(queries)} | Qrels: {len(qrels)}")

# -------------------------
# 2) Preprocess / mappings
# -------------------------
corpusid_to_docid = {int(item["corpus-id"]): item["doc-id"] for item in corpus}
docid_to_docs_idx = {docs[i]["doc-id"]: i for i in range(len(docs))}

qrels_by_query = defaultdict(set)
for row in qrels:
    qid = int(row["query-id"])
    corpus_id = int(row["corpus-id"])
    docid = corpusid_to_docid.get(corpus_id, None)
    if docid is None:
        continue
    docs_idx = docid_to_docs_idx.get(docid, None)
    if docs_idx is None:
        continue
    if float(row.get("score", 0)) >= 1.0:
        qrels_by_query[qid].add(docs_idx)

print(f"Qrels: queries with positives: {sum(1 for v in qrels_by_query.values() if len(v)>0)}")

queries_en = [q for q in queries if str(q.get("language", "")).lower().startswith("eng")]
print(f"English queries: {len(queries_en)} / {len(queries)} total")

queries_en_list = [(int(q["query-id"]), q["query"]) for q in queries_en]

# -------------------------
# 3) Load embedding model
# -------------------------
print("Loading embedding model:", EMBEDDING_MODEL_NAME)
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)

# -------------------------
# 4) Build corpus embeddings
# -------------------------
print("Preparing corpus texts (using docs.summary)...")
corpus_texts = docs["summary"]
doc_ids = docs["doc-id"]

print("Encoding corpus (this may take time)...")
corpus_embeddings = embedder.encode(
    corpus_texts, batch_size=16, convert_to_numpy=True, show_progress_bar=True
)
d = corpus_embeddings.shape[1]
index = faiss.IndexFlatIP(d)
faiss.normalize_L2(corpus_embeddings)
index.add(corpus_embeddings)
print("FAISS index built with", index.ntotal, "vectors")

# -------------------------
# Retrieval + Eval helpers
# -------------------------
def retrieve_topk_from_index(query_text, top_k=TOP_K):
    q_emb = embedder.encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, top_k)
    inds = [int(x) for x in indices[0]]
    scs = [float(x) for x in scores[0]]
    return list(zip(inds, scs))

def recall_at_k_for_query(qid, retrieved_inds, k=TOP_K):
    positives = qrels_by_query.get(qid, set())
    if not positives:
        return None
    retrieved_topk = set(retrieved_inds[:k])
    hit = len(positives & retrieved_topk) > 0
    return 1.0 if hit else 0.0

def evaluate_recall(at_k=TOP_K, max_queries=200):
    hits = []
    considered = 0
    for (qid, qtext) in queries_en_list:
        if len(qrels_by_query.get(qid, [])) == 0:
            continue
        res = retrieve_topk_from_index(qtext, top_k=at_k)
        inds = [i for i,s in res]
        r = recall_at_k_for_query(qid, inds, k=at_k)
        if r is None:
            continue
        hits.append(r)
        considered += 1
        if max_queries and considered >= max_queries:
            break
    if considered == 0:
        return None
    return sum(hits) / len(hits)

print(f"Evaluating baseline recall@{TOP_K}...")
baseline_recall = evaluate_recall(at_k=TOP_K, max_queries=200)
print(f"Baseline Recall@{TOP_K}: {baseline_recall:.4f}")

# -------------------------
# 5) Prepare training triplets
# -------------------------
print("Preparing training triplets...")
train_examples = []
initial_retrieval_per_query = {}
for (qid, qtext) in queries_en_list:
    res = retrieve_topk_from_index(qtext, top_k=TOP_K*2)
    initial_retrieval_per_query[qid] = [i for i,s in res]

for (qid, qtext) in queries_en_list:
    positives = list(qrels_by_query.get(qid, []))
    if not positives:
        continue
    pos = random.choice(positives)
    retrieved = initial_retrieval_per_query.get(qid, [])
    hard_neg = None
    for cand in retrieved:
        if cand not in positives:
            hard_neg = cand
            break
    if hard_neg is None:
        cand = random.randrange(len(corpus_texts))
        if cand in positives:
            continue
        hard_neg = cand
    train_examples.append(InputExample(texts=[qtext, corpus_texts[pos], corpus_texts[hard_neg]]))

print(f"Prepared {len(train_examples)} triplet training examples")

if len(train_examples) > 0:
    print("Fine-tuning embedding model...")
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=TRAIN_BATCH_SIZE)
    train_loss = losses.TripletLoss(
        model=embedder,
        distance_metric=losses.TripletDistanceMetric.COSINE,
        triplet_margin=0.3
    )
    warmup_steps = max(1, int(len(train_dataloader) * TRAIN_EPOCHS * 0.1))
    embedder.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=TRAIN_EPOCHS,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        optimizer_params={'lr': LR},
    )

    print("Re-encoding corpus with fine-tuned model...")
    corpus_embeddings = embedder.encode(corpus_texts, batch_size=16, convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(corpus_embeddings)
    index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
    index.add(corpus_embeddings)
    print("Re-built FAISS index with fine-tuned embeddings")

    finetune_recall = evaluate_recall(at_k=TOP_K, max_queries=200)
    print(f"Post-finetune Recall@{TOP_K}: {finetune_recall:.4f}")

# -------------------------
# 6) Groq API for ICL answers
# -------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "llama-3-70b-8192"

from groq import Groq

# Create Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_groq_with_context(question, top_k=8):
    results = retrieve_topk_from_index(question, top_k=top_k)
    context_snippets = []
    for idx, score in results:
        snippet = corpus_texts[idx][:300].replace("\n", " ")
        context_snippets.append(
            f"[Doc: {doc_ids[idx]} | Score: {score:.4f}] {snippet}"
        )
    context_text = "\n".join(context_snippets)

    prompt = f"""You are an ESG assistant. Answer using only the context provided below.
If the information is not present, respond with "Not mentioned in the report."

Context:
{context_text}

Question: {question}
Answer:"""

    chat_completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # ✅ supported Groq model
        messages=[
            {"role": "system", "content": "You are an ESG assistant. Only use the context provided."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=256,
    )

    return chat_completion.choices[0].message.content


# -------------------------
# Demo Queries
# -------------------------
sample_questions = [
    "Which brands are owned by Restaurant Brands International (RBI)?",
    "What sustainability goals are described in the report?",
    "How is McDonald's reducing packaging waste?",
    "What steps has McDonald's taken to improve food quality and safety?",
    "What environmental targets are mentioned for 2023?",
    "How is the company addressing climate change?",
    "What commitments are made toward renewable energy use?",
    "How does the company support local communities?",
    "What progress has been made in recycling or waste management?",
    "What social responsibility initiatives are highlighted?"
]


for q in sample_questions:
    print("\n=== Question:", q, "===")
    answer = ask_groq_with_context(q, top_k=8)
    print("Answer:", answer)

print("\nDone.")