# Sentiment-Analysis
Advanced Project for Sentiment Analysis


# Sentiment Analysis Project

## Overview
This project implements a sentiment analysis solution using a combination of traditional Machine Learning (ML) models and Deep Learning (DL) models. It's designed to classify social media text into positive or negative sentiment. The pipeline includes synthetic data generation, text preprocessing, model training, performance evaluation with various metrics and visualizations, and a live prediction function.

## Features
- Synthetic Data Generatio Creates a balanced dataset of social media-like text with positive and negative labels.
- Text Preprocessing: Includes TF-IDF vectorization for traditional ML models and Tokenization/Padding for LSTM models.
- Multiple Model Training: Trains and evaluates several models:
    - Traditional ML: Logistic Regression, Random Forest, XGBoost.
    - Deep Learning: Long Short-Term Memory (LSTM).
- Performance Evaluation: Calculates and displays Accuracy, Precision, Recall, and F1-score for all trained models.
- Visualizations: Generates insightful plots for model comparison and data understanding:
    - Model Performance Bar Chart
    - Model Performance Line Chart
    - Receiver Operating Characteristic (ROC) Curves
    - Confusion Matrix for the best performing model
    - Sentiment Distribution Histogram
- Model Persistence: Saves trained models, TF-IDF vectorizer, and Keras tokenizer for later use.
- Live Prediction: Provides a function to predict sentiment for new text inputs using any of the trained models.

## Models Implemented
- Logistic Regression: A linear model for binary classification.
- Random Forest Classifier: An ensemble learning method using decision trees.
- XGBoost Classifier: An optimized distributed gradient boosting library.
- Long Short-Term Memory (LSTM): A type of recurrent neural network (RNN) well-suited for sequence data like text.

## Project Structure
The project is organized into several key parts within the Colab notebook:
1.  Data Generation (`QY57HDSogg4z`): Creates `social_media_data.csv`.
2.  Sentiment Analysis Pipeline (`rN_8Fh4oe0w_`): Handles data loading, preprocessing, training of all models, evaluation, saving models, and generating most visualizations.
3.  Visualization Cells (`46f59f7c`, `390ff8eb`, `7905c002`, `4551001a`, `69c52236`)**: Dedicated cells for displaying various charts and plots.
4.  Utility Cells (`7c7d2925`): Installs necessary libraries and downloads NLTK data.
5.  Streamlit App (`gMRQGOHGaDLu`): (Currently commented out or non-functional as it expects joblib files which are not loaded). This cell is intended to run a Streamlit dashboard locally, using the saved models.

## Setup and How to Run

### Prerequisites
- Python 3.x
- Google Colab environment (recommended)

### Installation
Most necessary libraries will be installed automatically by running the provided cells. However, ensure you have the following installed if running outside Colab or if an installation cell is missed:

```bash
pip install pandas scikit-learn xgboost tensorflow plotly seaborn joblib nltk streamlit transformers
```

### Running the Notebook
1.  Open the Colab Notebook: Load this `.ipynb` file into Google Colab.
2.  Run cells in order: Execute the cells sequentially from top to bottom.
    -   The **Data Generation cell (`QY57HDSogg4z`) will create the `social_media_data.csv` file.
    -   The NLTK download cell (`7c7d2925`) will ensure necessary linguistic data is available.
    -   The Sentiment Analysis Pipeline cell (`rN_8Fh4oe0w_`) will perform the core tasks: load data, preprocess, train traditional ML and LSTM models, evaluate them, save the artifacts, and display initial visualizations.
    -   Other visualization cells will display the various plots mentioned in the Features section.

### Output
Upon successful execution of the pipeline, you will see:
-   Confirmation of synthetic dataset creation.
-   Model summaries (e.g., for LSTM).
-   A table summarizing the performance (Accuracy, Precision, Recall, F1) of all trained models.
-   Interactive Plotly visualizations (bar charts, line charts, ROC curves).
-   Static Matplotlib/Seaborn plots (confusion matrix, sentiment distribution histogram).
-   Example live predictions demonstrating the `predict_sentiment` function for Logistic Regression and LSTM.

## Example Live Prediction
After running the main pipeline cell (`rN_8Fh4oe0w_`), you can use the `predict_sentiment` function directly:


# Example prediction using Logistic Regression
print("Example prediction (Logistic Regression):", predict_sentiment("I really enjoyed this service!", "Logistic Regression"))
print("Example prediction (LSTM):", predict_sentiment("This is absolutely terrible!", "LSTM"))
```
