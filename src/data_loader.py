import pandas as pd


def load_data():
    corpus = pd.read_parquet("hf://datasets/BeIR/quora/corpus/corpus-00000-of-00001.parquet")
    queries = pd.read_parquet("hf://datasets/BeIR/quora/queries/queries-00000-of-00001.parquet")

    splits = {'validation': 'dev.tsv', 'test': 'test.tsv'}
    qrels = pd.read_csv("hf://datasets/BeIR/quora-qrels/" + splits["validation"], sep="\t")
    qrels_test = pd.read_csv("hf://datasets/BeIR/quora-qrels/" + splits["test"], sep="\t")

    corpus['_id'] = corpus['_id'].astype("Int64")
    queries['_id'] = queries['_id'].astype("Int64")

    return corpus, queries, qrels, qrels_test

