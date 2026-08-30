[README.md](https://github.com/user-attachments/files/31608947/README.md)
# Sentiment Analysis of X (Twitter) Data

A complete NLP pipeline that analyzes public sentiment expressed in tweets on **X (formerly Twitter)**, using natural language processing and machine learning to classify tweets as **Positive**, **Neutral**, or **Negative**, and to uncover sentiment patterns across specific topics.

---

## Project Objective

Undertake a sentiment analysis of X data to gain insight into prevailing public sentiment. This project defines concrete research questions, applies NLP preprocessing and text classification, and uses statistical analysis and visualization to surface patterns in sentiment.

### Research Questions
1. **RQ1 — Overall sentiment:** What is the overall distribution of positive, negative, and neutral sentiment in the dataset?
2. **RQ2 — Topic-level sentiment:** How does sentiment vary across specific topics/entities mentioned in tweets (e.g., political figures, parties, the economy, elections)?
3. **RQ3 — Language patterns:** What words and phrases most strongly characterize positive vs. negative tweets?
4. **RQ4 — Predictive modeling:** Can a machine learning model reliably classify tweet sentiment from text alone, and which algorithm performs best?

---

## Dataset

- **File:** `data/X_data.csv`
- **Rows:** ~163,000 tweets (after removing nulls/duplicates)
- **Columns:**
  | Column | Description |
  |---|---|
  | `clean_text` | Raw tweet text |
  | `category` | Sentiment label: `-1` = Negative, `0` = Neutral, `1` = Positive |

---

## Project Structure

```
x-sentiment-analysis/
├── data/
│   ├── X_data.csv              # Raw dataset
│   └── processed_data.csv      # Cleaned dataset (generated)
├── src/
│   ├── preprocess.py           # Text cleaning & NLP preprocessing
│   ├── eda.py                  # Exploratory data analysis & visualizations
│   ├── topic_analysis.py       # Topic-based sentiment breakdown
│   └── train_model.py          # ML model training & evaluation
├── outputs/
│   ├── figures/                # All generated charts (PNG)
│   ├── models/
│   │   └── best_model.pkl      # Saved best-performing model
│   └── model_report.txt        # Full classification reports
├── main.py                     # Runs the entire pipeline end-to-end
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Methodology

1. **Data Cleaning & Preprocessing** (`src/preprocess.py`)
   - Lowercasing, URL/mention/hashtag-symbol removal, digit and punctuation stripping
   - Stopword removal and lemmatization (NLTK)
   - Deduplication and null handling

2. **Exploratory Data Analysis** (`src/eda.py`)
   - Sentiment class distribution (bar + pie charts)
   - Tweet length distribution by sentiment
   - Word clouds per sentiment class
   - Top frequent words per sentiment class

3. **Topic-Based Sentiment Analysis** (`src/topic_analysis.py`)
   - Keyword-based topic tagging (e.g., Modi, Congress, BJP, Economy, Election, Corruption)
   - Sentiment composition (%) per topic, visualized as a stacked bar chart

4. **Sentiment Classification Modeling** (`src/train_model.py`)
   - Feature extraction via **TF-IDF** (unigrams + bigrams, top 20,000 features)
   - Models trained: **Logistic Regression**, **Multinomial Naive Bayes**, **Linear SVM**
   - Evaluation via accuracy, macro F1-score, and confusion matrices
   - Best model automatically selected and saved

---

## Results

### Overall Sentiment Distribution
| Sentiment | Count | Share |
|---|---|---|
| Positive | 72,244 | 44.3% |
| Neutral | 55,143 | 33.9% |
| Negative | 35,509 | 21.8% |

![Sentiment Distribution](outputs/figures/sentiment_distribution.png)

### Sentiment by Topic
Sentiment composition varies meaningfully by topic — e.g., tweets mentioning **"Corruption"** skew far more negative (38.5%) than the dataset average, while **"Election"**-related tweets skew more positive (48.4%).

![Sentiment by Topic](outputs/figures/sentiment_by_topic.png)

### Model Performance

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.876 | 0.868 |
| Naive Bayes | 0.727 | 0.699 |
| **Linear SVM (best)** | **0.892** | **0.883** |

![Model Comparison](outputs/figures/model_comparison.png)

The **Linear SVM** classifier achieved the best performance and was saved as the final model (`outputs/models/best_model.pkl`).

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/x-sentiment-analysis.git
cd x-sentiment-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
python main.py
```

This regenerates `data/processed_data.csv`, all charts in `outputs/figures/`, and the trained model in `outputs/models/`.

### Run individual steps (optional)
```bash
python src/preprocess.py       # Step 1: clean the data
python src/eda.py              # Step 2: generate EDA charts
python src/topic_analysis.py   # Step 3: topic-level sentiment
python src/train_model.py      # Step 4: train & evaluate models
```

### Use the trained model for a new prediction
```python
import joblib
model = joblib.load("outputs/models/best_model.pkl")
print(model.predict(["the government did a great job today"]))
# -> ['Positive']
```

---

## Tech Stack
- **Python 3.10+**
- `pandas`, `numpy` — data manipulation
- `nltk` — text preprocessing (stopwords, lemmatization)
- `scikit-learn` — TF-IDF vectorization & ML models
- `matplotlib`, `seaborn`, `wordcloud` — visualization

---

## Future Improvements
- Incorporate transformer-based models (e.g., BERT/DistilBERT) for improved accuracy
- Add time-series sentiment tracking if timestamps become available
- Expand topic list with dynamic topic modeling (LDA / BERTopic)
- Deploy as an interactive dashboard (Streamlit/Dash)

---

## License
This project is released under the MIT License. See [LICENSE](LICENSE) for details.
