# -Naive_Bayes_For-_Machine_Learning
An AI-enabled workflow assistant built with Python and Scikit-Learn that classifies operational messages as Urgent or Routine using Multinomial Naive Bayes for automated message routing.
# Operational Message Routing Classifier

An AI-enabled workflow assistant that automatically classifies operational and industrial messages into **Urgent** or **Routine** categories to streamline alert routing and incident response.

## Overview
In automated environments, distinguishing between critical system alerts and standard status updates is essential. This project implements a supervised Natural Language Processing (NLP) pipeline using **Bag-of-Words (`CountVectorizer`)** and a **Multinomial Naive Bayes** classifier to categorize incoming operational logs in real time.

## Features
* **Text Vectorization:** Converts raw operational text into numerical word-count matrices using `CountVectorizer`.
* **Probabilistic Classification:** Uses `MultinomialNB` to predict message urgency and calculate class probabilities.
* **Model Evaluation:** Generates a complete classification breakdown including Accuracy, Precision, Recall, F1-Score, and a visual Confusion Matrix.
* **Real-Time Inference:** Supports instant classification on unseen operational messages.

## Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** `pandas`
* **Machine Learning:** `scikit-learn`
* **Visualization:** `matplotlib`

## Workflow Pipeline
1. **Data Preparation:** Structures labeled operational messages (`Urgent` vs. `Routine`) into a Pandas DataFrame.
2. **Train-Test Split:** Applies a stratified 75% training / 25% testing split (`random_state=42`) to preserve class balance.
3. **Feature Extraction:** Fits `CountVectorizer` strictly on training data to prevent data leakage.
4. **Model Training:** Trains a Multinomial Naive Bayes model on the vectorized word counts.
5. **Evaluation & Inference:** Evaluates performance metrics on test data and predicts routing classes for new incoming alerts.

## Model Performance
On the evaluation test set, the baseline model achieved:
* **Overall Accuracy:** `75%`
* **Urgent Class:** Precision `1.00` | Recall `0.50` | F1-Score `0.67`
* **Routine Class:** Precision `0.67` | Recall `1.00` | F1-Score `0.80`

### Sample Predictions

| Incoming Message | Predicted Class |
| :--- | :--- |
| `"motor failure needs immediate action"` | **Urgent** |
| `"daily report completed"` | **Routine** |

## Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install pandas scikit-learn matplotlib tabulate
```

### Running the Code
1. Clone this repository:
   ```bash
   git clone https://github.com
   ```
2. Open the `.ipynb` notebook in **Google Colab** or **Jupyter Notebook**.
3. Run all cells sequentially to train the model, view evaluation metrics, and generate the confusion matrix plot.

## Author
**Misbah Imran**
