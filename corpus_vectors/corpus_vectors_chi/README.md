# Corpus Vectors (Child Data)

This folder contains pre-extracted word embeddings for the vocabulary used in the
child-directed-speech ("chi" / `leo.csv`) part of the DiTrNet project.

## Source

The word vectors were extracted from the pre-trained German FastText model:

**FastText German Word Vectors (cc.de.300)**
- Source: https://fasttext.cc/docs/en/crawl-vectors.html
- Model: Common Crawl German (`cc.de.300.vec.gz`)
- Dimensions: 300
- Training: Skip-gram with subword information

## Files

- `corpus_vectors.vec` - Word2Vec text format containing the word vectors (300 dimensions each) for the vocabulary appearing in `data/leo.csv`
- `coverage_report.txt` - Report showing vocabulary coverage statistics (types/tokens found vs. out-of-vocabulary)
- `colab_extract_vectors.ipynb` - Notebook used to extract this vocabulary's vectors from the full FastText model on Google Colab

## Extraction

Only the words appearing in the corpus (Subject, Verb, DO, AO columns of `data/leo.csv`) were extracted from the full FastText model to create a compact, project-specific vocabulary file. See [`documentation_colab_fasttext.txt`](../documentation_colab_fasttext.txt) for the full extraction procedure.
