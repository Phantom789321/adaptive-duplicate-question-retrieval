import numpy as np
import pandas as pd
import time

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
    
    
    
def evaluate(retriever, queries, qrels, k=50):
    if k<50:
        raise ValueError("Invalid k.")

    truths = qrels[qrels['query-id'].isin(queries['_id'])].groupby('query-id')['corpus-id'].agg(set).to_dict()
    res = []

    for query in queries.to_dict(orient='records'):
        query_id = query['_id']
        query_text = query['text']
        if query_id not in truths:
            raise ValueError("Query not in qrels.")
        
        ground_truths = truths[query_id]

        start = time.perf_counter()
        retrieved = retriever.retrieve(query_text, k)
        end = time.perf_counter()
        latency_ms = (end-start) * 1000

        retrieved_ids = retrieved['_id'].to_list()
        reranked = bool(retrieved['reranked'].iloc[0]) if 'reranked' in retrieved.columns else False

        res.append({'query_id': query_id, 'recall@5': recall_k(retrieved_ids, ground_truths, 5), 'recall@10': recall_k(retrieved_ids, ground_truths, 10), 
                    'recall@50': recall_k(retrieved_ids, ground_truths, 50), 'rr@10': reciprocal_rank_k(retrieved_ids, ground_truths, 10), 
                    'ndcg@10': ndcg_k(retrieved_ids, ground_truths, 10), 'latency_ms': latency_ms, 'retrieved_ids': retrieved_ids, 
                    'retrieved_scores': retrieved['score'].to_list(), 'reranked': reranked})
    
    return pd.DataFrame(res)


def aggregate_results(results):
    if results is None or results.empty:
        raise ValueError("Invalid parameter.")
    
    return {
    "num_queries": len(results),
    "mean_recall@5": results['recall@5'].mean(),
    "mean_recall@10": results['recall@10'].mean(),
    "mean_recall@50": results['recall@50'].mean(),
    "mrr@10": results['rr@10'].mean(),
    "mean_ndcg@10": results['ndcg@10'].mean(),
    "mean_latency_ms": results['latency_ms'].mean(),
    "p50_latency_ms": results['latency_ms'].quantile(0.5),
    "p95_latency_ms": results['latency_ms'].quantile(0.95),
    "p99_latency_ms": results['latency_ms'].quantile(0.99),
    'rerank_rate': results['reranked'].mean(),
    'num_reranked': int(results['reranked'].sum()),
    'mean_ce_pairs': 50 * results['reranked'].mean()
    }

