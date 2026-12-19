import numpy as np
import pandas as pd

def precision_at_k(ranked_ids, relevant_ids, k=5):
    top = list(ranked_ids)[:k]
    return sum(x in relevant_ids for x in top) / k if k else 0.0

def recall_at_k(ranked_ids, relevant_ids, k=5):
    if not relevant_ids:
        return 0.0
    return sum(x in relevant_ids for x in list(ranked_ids)[:k]) / len(relevant_ids)

def reciprocal_rank(ranked_ids, relevant_ids):
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0

def average_precision_at_k(ranked_ids, relevant_ids, k=10):
    if not relevant_ids:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(list(ranked_ids)[:k], start=1):
        if doc_id in relevant_ids:
            hits += 1
            total += hits / rank
    return total / min(len(relevant_ids), k)

def ndcg_at_k(ranked_ids, relevance, k=10):
    rel = np.array([relevance.get(x, 0) for x in list(ranked_ids)[:k]], dtype=float)
    discounts = np.log2(np.arange(2, len(rel)+2))
    dcg = float(np.sum((2**rel - 1) / discounts))
    ideal = np.array(sorted(relevance.values(), reverse=True)[:k], dtype=float)
    idcg = float(np.sum((2**ideal - 1) / np.log2(np.arange(2, len(ideal)+2))))
    return dcg / idcg if idcg else 0.0

def evaluate_runs(run_df, qrels_df):
    """
    run_df columns: query_id, method, rank, doc_id
    qrels_df columns: query_id, doc_id, relevance (0,1,2)
    """
    rows = []
    for (qid, method), group in run_df.groupby(["query_id", "method"]):
        ranked = group.sort_values("rank")["doc_id"].astype(str).tolist()
        q = qrels_df[qrels_df.query_id.astype(str) == str(qid)]
        rel_map = dict(zip(q.doc_id.astype(str), q.relevance.astype(int)))
        relevant = {d for d, grade in rel_map.items() if grade > 0}
        rows.append({
            "query_id": qid, "method": method,
            "P@5": precision_at_k(ranked, relevant, 5),
            "R@5": recall_at_k(ranked, relevant, 5),
            "MRR": reciprocal_rank(ranked, relevant),
            "MAP@10": average_precision_at_k(ranked, relevant, 10),
            "nDCG@10": ndcg_at_k(ranked, rel_map, 10)
        })
    return pd.DataFrame(rows)
