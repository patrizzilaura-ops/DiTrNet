# DiTrNet Project Structure

This document describes the folder structure and contents of the DiTrNet
(Ditransitive Exemplar Network) project.

---

## Overview

```
DiTrNet/
├── data/                               # Input corpora
├── corpus_vectors/                     # Word embeddings (per corpus)
├── generating_network/                 # Network construction (both corpora)
├── analyses/                           # All network analyses
│   ├── input/                          # Analyses of the adult-speech network
│   ├── chi/                            # Analyses of the child-speech network
│   │   └── net_dev/                    # Developmental-layer analyses (n1-n4)
├── requirements.txt                    # Python dependencies
├── install_fasttext                    # FastText library install instructions
├── LICENSE
├── CITATION.cff
├── README.md
└── FOLDER_STRUCTURE.md                 # This document
```

---

## Detailed Structure

### `/data/`
Input corpora.

| File | Description |
|------|-------------|
| `input.csv` / `input.xlsx` | **Adult-speech corpus**: 2,879 exemplars with 5 features (Subject, Verb, DO, AO, Argument order) |
| `leo.csv` / `leo.xlsx` | **Child-speech corpus** ("Leo" longitudinal corpus): 403 exemplars, same 5 features plus a `network_layer` column (n1–n4) marking the chronological developmental stage |
| `Coding data article 4.docx` | Manuscript coding notes (not tracked in git; see `.gitignore`) |

---

### `/corpus_vectors/`
Pre-extracted FastText word embeddings, one subfolder per corpus.

| Path | Description |
|------|-------------|
| `corpus_vectors_input/` | Vectors for the adult-speech vocabulary (`corpus_vectors.vec`, `coverage_report.txt`, `README.md`, `similarity_check/`) |
| `corpus_vectors_chi/` | Vectors for the child-speech vocabulary (`corpus_vectors.vec`, `coverage_report.txt`, `README.md`, `colab_extract_vectors.ipynb`) |
| `documentation_colab_fasttext.txt` | Methodological documentation of the vector-extraction procedure (Google Colab) |
| `install_fasttext` | FastText library install instructions (copy of the root-level file) |
| `fasttext_model/` | **Not tracked in git** (~12GB): the full pretrained `cc.de.300` FastText model used to extract the project-specific vectors above |

**Source**: Vectors extracted from the [FastText German Common Crawl model](https://fasttext.cc/docs/en/crawl-vectors.html)

---

### `/generating_network/`
Core network construction script and outputs for both corpora.

| File | Description |
|------|-------------|
| `build_exemplar_network.py` | **Main script**: builds the exemplar-pair similarity matrix for either corpus (set via `NETWORK_TAG=input`\|`chi`) following the 4-step algorithm described in the module docstring |
| `exemplar_network_input.npy` / `.pkl` | Output: 2,879 × 2,879 similarity matrix for the adult-speech network (NumPy array / pandas DataFrame) |
| `exemplar_network_chi.npy` / `.pkl` | Output: 403 × 403 similarity matrix for the child-speech network |
| `exemplar_metadata_input.csv` / `exemplar_metadata_chi.csv` | Per-exemplar metadata for each corpus |
| `exemplar_feature_contributions_input.npz` / `_chi.npz` | Per-feature-slot (Subject/Verb/DO/AO) contribution matrices, saved alongside each network |

---

### `/analyses/`
All network analyses, organized by corpus.

#### `/analyses/input/` — adult-speech network
| File | Description |
|------|-------------|
| `analyses_input.py` | Main analysis script (Q1–Q10: topology, edge-weight distribution, node strength, assortativity, feature contributions, …) |
| `load_network_input.py` | Shared network-loading utility |
| `visualization.py` | Network layout visualization |
| `results.csv` | Machine-readable answers to all questions |
| `network_visualization.png` | Rendered network layout |
| `q04_edge_weight_distribution.png` | Edge-weight histogram |
| `q05_qq_plot.png` | Q-Q plot for normality test |
| `q07_node_strength_distribution.png` | Node-strength histogram |
| `q08_top100_nodes.csv` / `q08_bottom100_nodes.csv` | Top/bottom 100 nodes by strength |
| `q09_feature_contributions.csv` | Feature-contribution analysis |
| `q10_strength_assortativity.png` | Strength-assortativity visualization |

#### `/analyses/chi/` — child-speech network
Same file set as `analyses/input/` (`analyses_chi.py`, `load_network_chi.py`,
`visualization.py`, `results.csv`, `q04`–`q10` outputs), applied to the 403-exemplar
child network, plus:

##### `/analyses/chi/net_dev/` — developmental-layer analyses (n1–n4)
Analyses comparing the four chronological developmental stages of the child corpus.

| Path | Description |
|------|-------------|
| `generating_networks/build_networks_by_layer.py` | Builds four self-contained exemplar networks, one per developmental stage (n1–n4) |
| `generating_networks/n1…n4/` | Per-layer `exemplar_network.npy/.pkl`, `exemplar_metadata.csv`, `exemplar_feature_contributions.npz` |
| `analyses/n1…n4/` | Per-layer topology analyses (same q04–q10 outputs as above) |
| `analyses/n1…n4/community detection/` | Leiden community detection results and edge-weight boxplots per layer |
| `analyses/n1…n4/HDBSCAN/` | HDBSCAN clustering results (`hdbscan.py`) per layer, as an alternative to Leiden |
| `analyses/run_community_detection.py` | Runs Leiden community detection on each layer |
| `analyses/hdbscan.py` | Runs HDBSCAN clustering (via `sklearn.cluster.HDBSCAN`) on each layer |
| `analyses/plot_community_edge_weight_distributions.py` | Plots per-community edge-weight distributions |
| `analyses/visualize_networks_by_layer.py` / `visualize_networks_combined.py` | Per-layer and combined network visualizations |
| `analyses/network_visualization_combined.png` | Combined visualization of all four layers |
| `analyses/multilayer_network/` | A stacked multilayer network connecting exemplars across consecutive developmental stages (`build_multilayer_network.py`), plus prototype-connectivity analyses (`prototype_analysis.py`) and cluster-to-cluster weight-share tables |
| `stats/permutation_test_layer_comparison.py` | Node-label permutation test comparing mean edge weight across developmental stages |
| `stats/documentation.txt` | Methodological write-up of the permutation test (rationale, procedure, results) |
| `stats/layer_comparison_results.csv` / `report_consecutive_layer_comparisons.txt` | Permutation-test results |

---

### `/` (Root directory)
Project-level files.

| File | Description |
|------|-------------|
| `README.md` | Project overview |
| `FOLDER_STRUCTURE.md` | This document |
| `requirements.txt` | Python package dependencies |
| `install_fasttext` | FastText library install instructions |
| `LICENSE` | MIT license |
| `CITATION.cff` | Citation metadata |

---

## Reproduction

To reproduce the analyses:

1. Install dependencies: `pip install -r requirements.txt`
2. Build a network: `NETWORK_TAG=input python generating_network/build_exemplar_network.py` (or `NETWORK_TAG=chi`)
3. Run the corpus-level analyses: `python analyses/input/analyses_input.py` (or `analyses/chi/analyses_chi.py`)
4. For the child-data developmental analyses, run the scripts in
   `analyses/chi/net_dev/` in the order listed under **Usage** in `README.md`

---

## Key Outputs

| Analysis | Primary Output |
|----------|----------------|
| Adult network construction | `generating_network/exemplar_network_input.npy` |
| Child network construction | `generating_network/exemplar_network_chi.npy` |
| Adult network statistics | `analyses/input/results.csv` |
| Child network statistics | `analyses/chi/results.csv` |
| Developmental community detection | `analyses/chi/net_dev/analyses/n1…n4/community detection/` |
| Developmental HDBSCAN clustering | `analyses/chi/net_dev/analyses/n1…n4/HDBSCAN/` |
| Multilayer (cross-stage) network | `analyses/chi/net_dev/analyses/multilayer_network/multilayer_network.pkl` |
| Developmental stage comparison | `analyses/chi/net_dev/stats/layer_comparison_results.csv` |
