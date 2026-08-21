# Restaurant Review Sentiment Analysis & Classification (NLP)

An end-to-end Natural Language Processing (NLP) and sentiment classification pipeline that analyzes Yelp restaurant reviews and predicts customer sentiment (1-Star Negative vs. 5-Star Positive) using vectorization and multiple supervised machine learning models.

---

##  Project Overview
Customer reviews provide crucial insights for businesses. This project processes raw text reviews, handles text normalization and lemmatization, transforms unstructured text into numerical vector spaces, and benchmarks several classification algorithms to find the most optimal sentiment predictor.

###  Key Objectives:
- Clean and standardize raw customer review text (lowercasing, punctuation/number removal, regex normalization).
- Tokenize and lemmatize words using `TextBlob` to extract base forms.
- Feature extraction using **Bag-of-Words** (`CountVectorizer` with n-grams).
- Benchmark **8 different classification models** on precision, recall, accuracy, and F1-score.
- Conduct live inference tests with custom review inputs.

---

##  Dataset & Preprocessing
- **Source:** Yelp Restaurant Reviews (`restaurant.csv` with over 10,000+ reviews).
- **Filtering:** Binary sentiment formulation focusing on extreme polarities:
  - **Class 1 (Negative):** 1-Star reviews
  - **Class 5 (Positive):** 5-Star reviews
- **Text Cleaning Pipeline:**
  1. Lowercasing
  2. Removal of punctuation (`[^\w\s]`) and digits (`\d+`)
  3. Removal of newline/carriage-return artifacts (`\n`, `\r`)
  4. Lemmatization via WordNet/TextBlob

---

##  Model Benchmarking & Results
Eight machine learning classifiers were trained and tested using an 90/10 train-test split:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **Logistic Regression** | **95.94%** | **0.9594** | **0.9594** | **0.9594** |
| 🥈 **Multinomial Naive Bayes** | 93.50% | 0.9350 | 0.9350 | 0.9350 |
| 🥉 **Gradient Boosting Classifier** | 92.93% | 0.9293 | 0.9293 | 0.9293 |
| 4️⃣ **AdaBoost Classifier** | 90.48% | 0.9048 | 0.9048 | 0.9048 |
| 5️⃣ **Random Forest Classifier** | 89.26% | 0.8926 | 0.8926 | 0.8926 |
| 6️⃣ **Bernoulli Naive Bayes** | 86.43% | 0.8643 | 0.8643 | 0.8643 |
| 7️⃣ **Decision Tree Classifier** | 86.43% | 0.8643 | 0.8643 | 0.8643 |
| 8️⃣ **K-Nearest Neighbors (KNN)** | 84.35% | 0.8435 | 0.8435 | 0.8435 |

> **Conclusion:** Logistic Regression outperformed all other models, achieving a peak **95.94% Accuracy & F1-score**, proving to be highly effective for high-dimensional sparse text vectors.

---

##  Tech Stack & Libraries
- **Language:** Python
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Visualization:** `seaborn`, `matplotlib`
- **Natural Language Processing:** `textblob`, `nltk`
- **Machine Learning:** `scikit-learn` (Classification, Vectorization, Model Evaluation)

---

##  How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/nlp-sentiment-analysis.git](https://github.com/your-username/nlp-sentiment-analysis.git)
   cd nlp-sentiment-analysis
