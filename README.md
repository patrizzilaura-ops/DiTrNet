# DiTrNet: Ditransitive Exemplar Network

An exemplar-based network model for analyzing German ditransitive constructions in
both adult-directed and child-directed speech. Each network is built from transcribed
utterances, where nodes are individual usage exemplars and edge weights represent the
degree of semantic and structural overlap between them.

## Overview

Two separate exemplar networks are built from two corpora:

- **`input`** — 2,879 exemplars of adult speech (`data/input.csv`)
- **`chi`** — 403 exemplars of child speech from the longitudinal "Leo" corpus
  (`data/leo.csv`), additionally split into four chronological developmental
  stages (`network_layer` column: n1–n4) for developmental analyses

Each network is constructed by computing pairwise similarity scores between
exemplars based on:

- **Lexical similarity** of four feature slots (Subject, Verb, Direct Object,
  Adjunct/Oblique Object) using FastText word embeddings
- **Structural similarity** based on argument-order patterns

## Network Construction

The similarity score between two exemplars is computed as:

```
score = sim(Subject_i, Subject_j) + sim(Verb_i, Verb_j)
      + sim(DO_i, DO_j) + sim(AO_i, AO_j) + word_order_bonus
```

Where:
- Each lexical similarity contribution is scaled to [0, 0.2]
- Matching imperative-subject markers (e.g. `[2s:imp]`) are credited as a
  subject match, since these tokens are out-of-vocabulary for the embedding model
- The word-order bonus is 0.2 if argument orders match, 0 otherwise
- Maximum possible score: 1.0 (identical in all features)

See [`generating_network/build_exemplar_network.py`](generating_network/build_exemplar_network.py)
for the full, commented implementation.

## Project Structure

See [`FOLDER_STRUCTURE.md`](FOLDER_STRUCTURE.md) for complete documentation of all
files and folders.

**Key directories:**
- `data/` — Input corpora (`input.csv`, `leo.csv`)
- `corpus_vectors/` — FastText word embeddings extracted for each corpus's vocabulary
- `generating_network/` — Network construction script and outputs (both corpora)
- `analyses/` — Network analyses for each corpus, including the child-data
  developmental-layer analyses (`analyses/chi/net_dev/`)

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- numpy, pandas, scipy
- networkx, python-igraph, leidenalg
- scikit-learn (HDBSCAN clustering)
- matplotlib, openpyxl

To extract word vectors from the full FastText model yourself, see
[`install_fasttext`](install_fasttext) and
[`corpus_vectors/documentation_colab_fasttext.txt`](corpus_vectors/documentation_colab_fasttext.txt).

## Usage

1. **Build a network** (adult or child corpus):
   ```bash
   NETWORK_TAG=input python generating_network/build_exemplar_network.py
   NETWORK_TAG=chi   python generating_network/build_exemplar_network.py
   ```

2. **Run the network analyses:**
   ```bash
   python analyses/input/analyses_input.py
   python analyses/chi/analyses_chi.py
   ```

3. **Child-data developmental-layer analyses** (community detection, HDBSCAN
   clustering, multilayer network, permutation tests across n1–n4):
   ```bash
   python analyses/chi/net_dev/generating_networks/build_networks_by_layer.py
   python analyses/chi/net_dev/analyses/run_community_detection.py
   python analyses/chi/net_dev/analyses/hdbscan.py
   python analyses/chi/net_dev/analyses/multilayer_network/build_multilayer_network.py
   python analyses/chi/net_dev/stats/permutation_test_layer_comparison.py
   ```

## Data

- **Adult input:** 2,879 exemplars of adult-directed utterances
- **Child input:** 403 exemplars from the longitudinal "Leo" corpus (CHILDES),
  split into four chronological developmental stages (n1–n4)
- **Features:** Subject, Verb, Direct Object (DO), Adjunct/Oblique Object (AO),
  Argument order
- **Word vectors:** Extracted from the [FastText German Common Crawl model](https://fasttext.cc/docs/en/crawl-vectors.html)

## Analyses

Each corpus (`input`, `chi`) has its own full-network analysis covering network
topology, edge-weight distribution, node-strength distribution and assortativity,
and feature-contribution breakdowns (see `analyses/<corpus>/results.csv`).

The child corpus additionally has a developmental analysis
(`analyses/chi/net_dev/`) comparing the four chronological stages (n1–n4):
- Per-layer network construction and topology analyses
- Leiden community detection and HDBSCAN clustering per layer
- A stacked multilayer network connecting exemplars across consecutive stages
- Node-label permutation tests comparing mean edge weight across stages

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
