# adaptive-duplicate-question-retrieval

## Overview

This project explores the use of adaptive Cross-Encoder reranking for duplicate question retrieval. The goal is to determine whether selectively reranking candidate questions based on retrieval confidence can reduce computational overhead while maintaining or improving retrieval performance.

The following retrieval methods are implemented and evaluated:

- TF-IDF
- Sentence-BERT (SBERT)
- Hybrid retrieval using weighted Reciprocal Rank Fusion (RRF)
- SBERT with unconditional and adaptive Cross-Encoder reranking
- Hybrid retrieval with unconditional and adaptive Cross-Encoder reranking

## Dataset and Models

The project uses the [BEIR Quora dataset](https://huggingface.co/datasets/BeIR/quora) and its [relevance judgments](https://huggingface.co/datasets/BeIR/quora-qrels), consisting of 522,931 corpus questions, 5,000 validation queries, and 10,000 testing queries.

Pretrained models:

- `sentence-transformers/all-MiniLM-L6-v2`
- `cross-encoder/ms-marco-MiniLM-L6-v2`

## Repository Structure

```text
src/          Retrieval, evaluation and optimization modules
notebooks/    Experiments and embedding generation
tests/        Unit and integration tests
data/cache/   Saved experimental results
```

## Setup

Clone the repository and create the Conda environment:

```bash
git clone https://github.com/Phantom789321/adaptive-duplicate-question-retrieval.git
cd adaptive-duplicate-question-retrieval
conda env create -f environment.yml
conda activate duplicate-retrieval
```

## Reproducing the Experiments

1. Open `notebooks/generate_quora_embeddings_colab.ipynb` in Google Colab, enable a GPU runtime, and run all cells.
2. Download the generated files and place them in `data/cache/`:
   - `minilm_corpus_embeddings.npy`
   - `minilm_corpus_ids.npy`
   - `minilm_metadata.json`
3. From the repository root, launch Jupyter:

```bash
cd notebooks
jupyter notebook
```

4. Open `Experiments.ipynb`, select the `duplicate-retrieval` environment, and run the cells in order.

The notebook handles dataset loading, retrieval, hyperparameter optimization, evaluation and visualization. The saved baseline results can be reused by setting `reuse_baseline_cache = True`. Set it to `False` to rerun all evaluations.

No model training is required. The RRF parameters and adaptive thresholds are selected using validation data before evaluating on the testing set.

## Results

| Method | Test nDCG@10 | Mean Latency (ms) |
|---|---:|---:|
| TF-IDF | 0.7284 | 38.12 |
| SBERT | 0.8754 | 32.03 |
| SBERT + CE | 0.8373 | 225.98 |
| SBERT + Adaptive CE | 0.8771 | 47.65 |
| Hybrid RRF | 0.8772 | 76.67 |
| Hybrid + CE | 0.8366 | 280.79 |
| Hybrid + Adaptive CE | 0.8759 | 93.64 |

Adaptive SBERT slightly improved retrieval performance while reducing the number of Cross-Encoder evaluations by 93.82% compared to unconditional reranking. Adaptive hybrid retrieval reduced Cross-Encoder evaluations by 97.16% but performed slightly worse than standalone hybrid retrieval.

Detailed experimental results and optimization data are available in `data/cache/`.

Latency measurements were collected across separate experimental runs.

## Testing

Run the following command from the repository root:

```bash
python -m pytest tests/ -q
```
