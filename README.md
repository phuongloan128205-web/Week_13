# 🧠 Fake News Detection using Machine Learning

## 📌 1. Introduction

This project focuses on **Fake News Detection**, a classification problem in Natural Language Processing (NLP).
The goal is to determine whether a news article is **Fake (1)** or **Real (0)** using machine learning techniques.

---

## 🎯 2. Objective

* Build a machine learning model to detect fake news
* Apply text preprocessing and feature extraction
* Evaluate model performance using standard metrics

---

## 📊 3. Dataset

The dataset consists of two CSV files:

* **Fake.csv** → Contains fake news articles
* **True.csv** → Contains real news articles

Each file includes a **text column** used for training.

---

## ⚙️ 4. Technologies Used

* Python
* pandas
* scikit-learn
* matplotlib

---

## 🔧 5. Methodology

### 🔹 Step 1: Data Loading

Load Fake.csv and True.csv and assign labels:

* Fake → 1
* Real → 0

### 🔹 Step 2: Data Preprocessing

* Combine datasets
* Shuffle data to avoid bias

### 🔹 Step 3: Feature Extraction

* Use **TF-IDF Vectorizer** to convert text into numerical features

### 🔹 Step 4: Model Training

* Use **Logistic Regression**

### 🔹 Step 5: Evaluation

Evaluate using:

* Accuracy
* Precision
* Recall
* F1-score

---

## ▶️ 6. How to Run

### Step 1: Create virtual environment

```bash
python -m venv venv
```

### Step 2: Activate environment

```bash
venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run project

```bash
python detection.py
```

---

## 📈 7. Results

Example output:

```
===== MODEL EVALUATION =====
Accuracy: 0.85
Precision: 0.87
Recall: 0.83
F1-score: 0.85
```

---

## 📊 8. Confusion Matrix

The confusion matrix is used to visualize model performance:

* True Positive
* True Negative
* False Positive
* False Negative

---

## ⚠️ 9. Discussion

* The model performs well on small datasets
* High accuracy may indicate **overfitting**
* Larger datasets provide more reliable evaluation

---

## ✅ 10. Conclusion

* Logistic Regression with TF-IDF is effective for text classification
* The model can distinguish fake and real news
* Further improvements can be made using larger datasets or advanced models

---

## 📂 11. Project Structure

```
Week_13/
│── detection.py
│── Fake.csv
│── True.csv
│── requirements.txt
│── README.md
```

---

## 📦 12. Dependencies

```
pandas
scikit-learn
matplotlib
```