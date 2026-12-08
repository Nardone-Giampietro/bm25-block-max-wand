# BM25 with Block-Max WAND

This information retrieval project implements a passage search engine in Python that ranks results with BM25. It uses Block-Max WAND (BMW) to speed up top-*k* retrieval and compares the resulting system with an exhaustive TF-IDF baseline on MS MARCO passages.

[Open the Jupyter notebook](BM25_with_Block_Max_WAND.ipynb)

## How it works

The notebook tokenizes and stems passages to build an inverted index. At query time, it traverses the posting lists for the query terms in document ID order using document-at-a-time (DAAT) evaluation. WAND uses upper bounds on term scores to find the next candidate, called the pivot. Block-Max WAND also stores an upper bound for each block of postings. When these local bounds cannot reach the current top-*k* threshold, the search can skip scoring those candidates while preserving the exhaustive BM25 result.

![Four posting lists in a WAND query, with document 4866 selected as the pivot](assets/wand-pivot.png)

*The diagram from the notebook shows WAND selecting document 4866. The maximum scores for the first two lists sum to 4.1. Adding the third brings the bound to 7.4, above the current threshold of 6.8. [Figure 2 from Ding and Suel (SIGIR 2011)](https://research.engineering.nyu.edu/~suel/papers/bmw.pdf).*

## Experiment

The notebook indexes roughly 8.8 million MS MARCO passages and evaluates the two rankers on the 43 queries with passage relevance judgments from TREC 2019. It retrieves up to 1,000 passages per query, using blocks of 32 postings for BM25, and evaluates the TREC runs with PyTerrier. The evaluation covers average precision (AP), MRR@10, nDCG@10, precision@10, and recall@1000.

| Pipeline | Mean query latency reported in the notebook |
| --- | ---: |
| BM25 with Block-Max WAND | 173 ms |
| Exhaustive TF-IDF | 268 ms |

On the reported Apple M4 Pro run, the BM25 pipeline had about **35% lower mean query latency** and higher average precision on **42 of 43 queries**. The latency comparison covers the full retrieval pipelines, which differ in both their scoring function and their use of pruning.

## Run locally

1. Install the dependencies in a Python environment and launch JupyterLab. The notebook was created with Python 3.12.

   ```bash
   python -m pip install jupyterlab nltk PyStemmer pandas tqdm pyterrier
   jupyter lab BM25_with_Block_Max_WAND.ipynb
   ```

2. Download the passage collection, the 2019 test queries, and the passage relevance judgments. Extract the collection archive and decompress the query file so that `collection.tsv`, `msmarco-test2019-queries.tsv`, and `2019qrels-pass.txt` sit next to the notebook. The collection archive is about 1 GB before extraction. The saved `FileNotFoundError` in the indexing cell is from a run without `collection.tsv`. [TREC 2019 Deep Learning Track data](https://microsoft.github.io/msmarco/TREC-Deep-Learning-2019#passage-ranking-dataset)

3. Select the Python kernel for that environment and run the notebook from top to bottom. It downloads NLTK's English stopwords and writes `tfidf_testrun.txt` and `bmw_testrun.txt`.

## Reference

Shuai Ding and Torsten Suel. *Faster Top-k Document Retrieval Using Block-Max Indexes*. SIGIR 2011. [Paper](https://doi.org/10.1145/2009916.2010048)
