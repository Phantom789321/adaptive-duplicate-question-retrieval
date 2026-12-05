import numpy as np


def recall_k(retrieved: list, ground_truths: set, k):
    if not ground_truths or k<=0:
        raise ValueError("Invalid parameters.")
    
    top_k = set(retrieved[:k])
    tp = len(top_k & ground_truths)

    return tp / len(ground_truths)


def reciprocal_rank_k(retrieved: list, ground_truths: set, k):
    if not ground_truths or k<=0:
        raise ValueError("Invalid parameters.")

    for i, doc in enumerate(retrieved[:k]):
        if doc in ground_truths:
            return 1.0 / (i+1)

    return 0.0


def ndcg_k(retrieved: list, ground_truths: set, k):
    if not ground_truths or k<=0:
        raise ValueError("Invalid parameters.")

    dcg = 0
    for i, doc in enumerate(retrieved[:k]):
        if doc in ground_truths:
            dcg += 1.0/np.log2(i+2)

    ideal_hits = min(k, len(ground_truths))
    idcg = 0
    for i in range(ideal_hits):
        idcg += 1.0/np.log2(i+2)

    return dcg / idcg
    
    
    
    
    