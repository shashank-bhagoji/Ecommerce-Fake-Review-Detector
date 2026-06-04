# Ecommerce Fake Review Detection using Hybrid NLP and Deep Learning

## Overview

This project focuses on detecting fake reviews in e-commerce platforms using a hybrid Artificial Intelligence and Natural Language Processing (NLP) approach. The system combines transformer-based deep learning models with machine learning techniques to classify reviews as genuine or fake.

The project uses Amazon Fashion review data and applies advanced text preprocessing, feature engineering, sentiment analysis, TF-IDF vectorization, and ensemble learning for accurate fake review detection.

---

## Features

* Fake vs Genuine review classification
* Hybrid Deep Learning + Machine Learning model
* Sentiment Analysis
* TF-IDF Feature Extraction
* DistilBERT Transformer Model
* LightGBM Classifier
* Ensemble Prediction System
* Text Cleaning and Preprocessing
* Probability-based Final Prediction

---

## Technologies Used

### Programming Language

* Python

### Libraries and Frameworks

* Pandas
* NumPy
* Scikit-learn
* NLTK
* Transformers
* PyTorch
* LightGBM
* Matplotlib
* Seaborn

---

## Dataset

The project uses Amazon Fashion Review Dataset containing:

* Review Text
* Ratings
* Helpful Votes
* Product Metadata
* User Information

---

## Project Workflow

### 1. Data Collection

* Import Amazon review datasets
* Merge metadata and review data

### 2. Data Preprocessing

* Remove null values
* Clean review text
* Remove special characters
* Tokenization
* Lowercasing

### 3. Feature Engineering

* Word Count Features
* Sentiment Score Features
* TF-IDF Features
* SVD Dimensionality Reduction

### 4. Fake Review Labeling

Rule-based labeling using:

* Repeated positive words
* Excessive punctuation
* Very short 5-star reviews
* Suspicious review patterns

### 5. Deep Learning Model

* DistilBERT model for semantic text understanding

### 6. Machine Learning Model

* LightGBM classifier for structured features

### 7. Hybrid Ensemble

Final prediction:

* 60% DistilBERT probability
* 40% LightGBM probability

### 8. Final Classification

* REAL REVIEW
* FAKE REVIEW

---

## Model Architecture

Hybrid Ensemble Model:

1. DistilBERT generates contextual text embeddings
2. TF-IDF extracts statistical text features
3. LightGBM processes engineered features
4. Ensemble combines both predictions

---

## Installation

### Clone Repository

```bash
git clone https://github.com/shashank-bhagoji/Ecommerce-Fake-Review-Detector.git
```

### Navigate to Project Folder

```bash
cd Ecommerce-Fake-Review-Detector
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk transformers torch lightgbm matplotlib seaborn
```

---

## Usage

### Run Notebook

Open the notebook in:

* Google Colab
* Jupyter Notebook

Run:

```bash
mldl2final.ipynb
```

---

## Example Prediction

Input Review:

```text
Amazing product!!! Best purchase ever!!!
```

Output:

```text
FAKE REVIEW
```

---

## Results

The model successfully detects suspicious and fake reviews using hybrid ensemble learning with improved prediction capability compared to standalone machine learning models.

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1-Score

---

## Applications

* E-commerce Review Monitoring
* Fake Review Filtering
* Customer Trust Enhancement
* Online Marketplace Quality Control
* Product Reputation Management

---

## Future Enhancements

* Real-time review monitoring
* Web application deployment
* Multi-language fake review detection
* Explainable AI integration
* Advanced transformer architectures

---

## Repository Structure

```text
Ecommerce-Fake-Review-Detector/
│
├── mldl2final.ipynb
├── README.md
├── .gitignore
```


