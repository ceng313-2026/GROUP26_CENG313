# GROUP26_CENG313

CENG313 Data Science Course Project — WSDM Cup Multilingual Chatbot Arena.

## Team

- **Group ID:** 26
- **Member 1:** Muhammet Kağan Kürkçü
- **Member 2:** Ömer Coşar

## Competition

[WSDM Cup - Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)

The project focuses on exploratory data analysis, text preprocessing, and baseline classification using the WSDM Cup Multilingual Chatbot Arena dataset.

The competition was already closed when this project was conducted. In addition, the provided test dataset contains only three records marked as `scored=False`. Therefore, an official Kaggle leaderboard score could not be obtained.

Model performance was evaluated using a held-out validation set. The reported metrics represent our local evaluation results, not an official competition score.

## Repository Structure

```text
GROUP26_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb
├── submission.csv
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   └── utils.py
├── data/          # Local competition data; do not commit
└── submissions/   # Reserved for submission files or score evidence
```

## Data Setup

1. Download the competition dataset from the Kaggle competition page.
2. Create a local `data/` directory in the repository.
3. Place the following files inside it:
   - `train.parquet`
   - `test.parquet`
   - `sample_submission.csv`
4. Do not upload competition data files to GitHub.

The `.gitignore` file excludes local data files.

## Environment Setup

Use Python 3.10 or newer.

Install the required packages:

```bash
pip install -r requirements.txt
```

## Assignment 1

Assignment 1 focused on exploratory data analysis, data preprocessing, and baseline classification.

The best evaluated model was an enhanced pairwise TF-IDF Logistic Regression model with response-length features.

- **Validation accuracy:** 60.05%
- **Validation macro F1-score:** 0.6001
- **Dummy baseline accuracy:** 51.68%

These metrics were obtained from a held-out validation split and should not be interpreted as official competition results.

## Assignment 2

Assignment 2 extends the previous work with further exploratory analysis, preprocessing, and model evaluation.

The notebook includes:

- Dataset inspection and exploratory data analysis.
- Missing and duplicate data handling.
- Language distribution analysis.
- Text preprocessing and feature extraction.
- Baseline model comparisons.
- Pairwise TF-IDF classification.
- Enhanced Logistic Regression model.
- Validation performance evaluation.
- Predictions for the provided test dataset.

### Model Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy Classifier | 51.68% | 0.3407 |
| TF-IDF + Logistic Regression | 50.84% | 0.5077 |
| Pairwise TF-IDF + Logistic Regression | 59.18% | 0.5914 |
| Enhanced Pairwise Logistic Regression | **60.05%** | **0.6001** |

The enhanced model uses pairwise TF-IDF features and response-length difference as an additional feature.

### Test Predictions

The final model generated predictions for the three available test records.

The resulting file is `submission.csv`, containing the required `id` and `winner` columns.

Since the test records are unscored, these predictions could not be evaluated through the official Kaggle leaderboard.

## How to Run

1. Clone the repository.
2. Download and prepare the competition data as described above.
3. Install the required dependencies.
4. Open `assignment2_solution.ipynb` using Jupyter Notebook or Google Colab.
5. Run the notebook cells in order.

For local execution, make sure the dataset paths in the notebook match your local `data/` directory.

## Notes

- Training and validation data are used for model development and evaluation.
- The three test records are used only to generate predictions.
- Validation metrics are local evaluation results, not official Kaggle scores.
- Identical prompts are kept within the same partition during group-based validation to reduce prompt leakage.
- Model preference predictions should not be interpreted as absolute measures of model quality.
