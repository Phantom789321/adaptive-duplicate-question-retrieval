import numpy as np
import pandas as pd
from src.evaluation import recall_k, reciprocal_rank_k, ndcg_k

FEATURE_NAMES = [
    "top_score",
    "score_margin",
    "top5_margin",
    "mean_top5_score",
    "mean_top10_score",
    "std_top5_score",
    "std_top10_score"
]

METRIC_NAMES = [
    "recall@5",
    "recall@10",
    "recall@50",
    "rr@10",
    "ndcg@10",
    "latency_ms"
]


def extract_features(scores):
    if len(scores) < 10:
        raise ValueError("Need at least 10 scores.")
    
    scores = np.array(scores, dtype=np.float64)

    return {
        'top_score': scores[0],
        'score_margin': scores[0]-scores[1],
        'top5_margin': scores[0]-scores[4],
        'mean_top5_score': np.mean(scores[:5]),
        'mean_top10_score': np.mean(scores[:10]),
        'std_top5_score': np.std(scores[:5]),
        'std_top10_score': np.std(scores[:10])
    }


def prepare_analysis(base_results, reranked_results):
    if set(base_results['query_id']) != set(reranked_results['query_id']):
        raise ValueError("Query IDs do not match.")
    
    merged = pd.merge(base_results, reranked_results, on='query_id', how='inner', suffixes=('_base', '_reranked'), validate='one_to_one')

    features = merged['retrieved_scores_base'].apply(extract_features).tolist()
    features_df = pd.DataFrame(features, index=merged.index)
    merged = pd.concat([merged, features_df], axis=1)

    merged["delta_ndcg"] = (merged["ndcg@10_reranked"] - merged["ndcg@10_base"])

    merged["delta_rr"] = (merged["rr@10_reranked"] - merged["rr@10_base"])

    for k in [5, 10, 50]:
        merged[f"delta_recall@{k}"] = (merged[f"recall@{k}_reranked"] - merged[f"recall@{k}_base"])

    merged["delta_latency_ms"] = (merged["latency_ms_reranked"] - merged["latency_ms_base"])

    threshold = 1e-8
    merged["ranking_effect"] = np.select([merged["delta_ndcg"] > threshold, merged["delta_ndcg"] < - threshold], ['beneficial', 'harmful'], default='neutral')

    return merged


def analyze_features(analysis_df: pd.DataFrame):
    return {
        'effect_distributions': analysis_df['ranking_effect'].value_counts(normalize=True),
        'feature_means': analysis_df.groupby("ranking_effect")[FEATURE_NAMES].mean(),
        'feature_correlations': analysis_df[FEATURE_NAMES + ["delta_ndcg"]].corr()["delta_ndcg"].drop("delta_ndcg")
        }


def evaluate_policy(analysis_df, mask, k=50):
    results = {}
    for metric in METRIC_NAMES:
        results[metric] = np.where(mask, analysis_df[f'{metric}_reranked'], analysis_df[f'{metric}_base']).mean()
    
    results["rerank_rate"] = mask.mean()
    results["mean_ce_pairs"] = k * mask.mean()

    return results


def optimize_threshold(analysis_df, features=FEATURE_NAMES, k=50):
    results = []

    for feature in features:
        values = analysis_df[feature]
        uniques = values.unique()

        high = np.nextafter(uniques.max(), np.inf)

        thresholds = np.append(uniques, high)

        for threshold in thresholds:
            mask = values < threshold
            results.append({
                'feature': feature,
                'threshold': threshold,
                **evaluate_policy(analysis_df, mask, k)
            })

    return pd.DataFrame(results).sort_values(['ndcg@10', 'rerank_rate'], ascending=[False, True])


def prepare_rrf_candidates(tfidf_results, sbert_results, qrels):
    tfidf_candidates = tfidf_results[['query_id', 'retrieved_ids']].copy()
    sbert_candidates = sbert_results[['query_id', 'retrieved_ids']].copy()

    if set(tfidf_candidates['query_id']) != set(sbert_candidates['query_id']):
        raise ValueError("Query IDs do not match.")
    
    merged = pd.merge(tfidf_candidates, sbert_candidates, on='query_id', how='outer', suffixes=('_tfidf', '_sbert'), validate='one_to_one')
    
    
    merged['ground_truth'] = merged['query_id'].map(qrels[qrels['query-id'].isin(merged['query_id'])].groupby('query-id')['corpus-id'].agg(set))
    
    if merged['ground_truth'].isna().any():
        raise ValueError("Missing ground truths.")

    cached = []
    for row in merged.to_dict(orient='records'):
        tfidf_ranks = {retrieved_id: rank for rank, retrieved_id in enumerate(row['retrieved_ids_tfidf'], 1)}
        sbert_ranks = {retrieved_id: rank for rank, retrieved_id in enumerate(row['retrieved_ids_sbert'], 1)}
        
        candidate_ids = list(dict.fromkeys(list(tfidf_ranks) + list(sbert_ranks)))
        tfidf_rank_array = np.array([tfidf_ranks.get(cand_id, np.inf) for cand_id in candidate_ids])
        sbert_rank_array = np.array([sbert_ranks.get(cand_id, np.inf) for cand_id in candidate_ids])

        cached.append({
            'query_id': row['query_id'],
            'candidate_ids': np.array(candidate_ids),
            'tfidf_ranks': tfidf_rank_array,
            'sbert_ranks': sbert_rank_array,
            'ground_truth': row['ground_truth']
        })

    return cached

def evaluate_rrf(cached, alpha, c, k=50):
    results = {}
    for metric in METRIC_NAMES:
        if metric != 'latency_ms':
            results[metric] = []

    for row in cached:
        scores = (1-alpha)/(c+row['tfidf_ranks']) + alpha/(c+row['sbert_ranks'])
        indices = np.argsort(-scores, kind='stable')[:k]
        ids = row['candidate_ids'][indices].tolist()
        truth = row['ground_truth']

        for k2 in [5, 10, 50]:
            results[f"recall@{k2}"].append(recall_k(ids, truth, k2))

        results['rr@10'].append(reciprocal_rank_k(ids, truth, 10))
        results['ndcg@10'].append(ndcg_k(ids, truth, 10))

    
    return {metric: np.mean(values) for metric, values in results.items()}


def optimize_rrf(cached, alphas, c_values, k=50):
    results = []

    for alpha in alphas:
        for c in c_values:
            results.append({
                'alpha': alpha,
                'c': c,
                **evaluate_rrf(cached, alpha, c, k)
            })

    return pd.DataFrame(results).sort_values(by='ndcg@10', ascending=False).reset_index(drop=True)