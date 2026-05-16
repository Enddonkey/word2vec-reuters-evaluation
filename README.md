# Word Embeddings Evaluation Project

This project evaluates word embeddings trained on the Reuters corpus:

- Project 1: CBOW
- Project 2: Skip-Gram
- Additional Project 2 variant: SGNS

The project follows the required three evaluation tasks: KNN similarity, SimLex-999 golden-standard similarity, and analogy reasoning.

## Project Structure

```text
Project1-and-2/
├── README.md
├── src/
│   ├── run_evaluations.py
│   ├── utils.py
│   ├── K-Nearest Neighbour template.py
│   ├── simlex-999 golden standard template.py
│   ├── analogical reasoning template.py
│   ├── simlex-999 golden standard templateLLY.py
│   └── evaluateCD.py
├── data/
│   ├── simlex-999.txt
│   └── analogical reasoning task.txt
├── embeddings/
│   ├── cbow.vec
│   ├── skipgram.vec
│   └── sgns.vec
├── outputs/
│   ├── knn/
│   ├── simlex/
│   ├── analogy/
│   └── figures/
├── reports/
│   ├── project_report.tex
│   ├── project_report.pdf
│   └── build/
├── docs/
│   └── original project requirement PDFs and extracted text
├── external/
│   └── plm-nlp-code/
└── build/
    └── cached Python files
```

## How to Run

Activate the course environment first:

```bash
conda activate ai
```

Run all evaluations:

```bash
python src/run_evaluations.py
```

Run one task manually after editing `MODEL` in the script:

```bash
python "src/K-Nearest Neighbour template.py"
python "src/simlex-999 golden standard template.py"
python "src/analogical reasoning template.py"
```

## Outputs

KNN:

- `outputs/knn/cbow_knn_output.txt`
- `outputs/knn/skipgram_knn_output.txt`
- `outputs/knn/sgns_knn_output.txt`
- `outputs/figures/*_knn_selected_words.png`

SimLex-999:

- `outputs/simlex/cbow_simlex_output.txt`
- `outputs/simlex/skipgram_simlex_output.txt`
- `outputs/simlex/sgns_simlex_output.txt`

Analogy:

- `outputs/analogy/cbow_analogy_output.txt`
- `outputs/analogy/skipgram_analogy_output.txt`
- `outputs/analogy/sgns_analogy_output.txt`
- `outputs/figures/*_analogy_vectors_64d.png`

Report:

- `reports/project_report.tex`
- `reports/project_report.pdf`

## Current Results

| Task | CBOW | Skip-Gram | SGNS |
|------|------|-----------|------|
| KNN Avg Similarity | 0.4914 | 0.5012 | 0.5435 |
| SimLex-999 Spearman rho | 0.1280 | 0.1328 | 0.0713 |
| Analogy Accuracy | 0.15% | 0.37% | 0.15% |

## Report Generation

Compile the report from the `reports` directory so image paths resolve correctly:

```bash
cd reports
pdflatex -interaction=nonstopmode project_report.tex
```

The generated PDF is `reports/project_report.pdf`.

## Notes

- `STUDENT_ID = 225040254` is used as the random seed for selecting 4 KNN words, 20 SimLex pairs, and 10 analogy examples.
- The analogy evaluation excludes the given words `A`, `B`, and `C` from nearest-neighbor search, as required by the project document.
- Only 4614 analogy questions have all four words covered by the trained vocabulary, so analogy accuracy is very low.
