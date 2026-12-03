# Corpus Vectors

This folder contains pre-extracted word embeddings for the vocabulary used in the DiTrSem project.

## Source

The word vectors were extracted from the pre-trained German FastText model:

**FastText German Word Vectors (cc.de.300)**
- Source: https://fasttext.cc/docs/en/crawl-vectors.html
- Model: Common Crawl German (`cc.de.300.vec.gz`)
- Dimensions: 300
- Training: Skip-gram with subword information

## Files

- `corpus_vectors.vec` - Word2Vec text format containing 1,027 word vectors (300 dimensions each) for the vocabulary appearing in the input corpus
- `coverage_report.txt` - Report showing vocabulary coverage statistics
- `similarity_check/` - Validation outputs for vector quality checks

## Extraction

Only the words appearing in the corpus (Subject, Verb type, DO, AO columns of `input_all.csv`) were extracted from the full FastText model to create a compact, project-specific vocabulary file.
