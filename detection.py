import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression

# =========================
# 1. LOAD DATA (LOCAL FILE)
# =========================
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add label
fake["label"] = 1   # Fake
true["label"] = 0   # Real

# Combine dataset
data = pd.concat([fake, true])

# =========================
# 2. SHUFFLE DATA (IMPORTANT)
# =========================
data = data.sample(frac=1).reset_index(drop=True)

# =========================
# 3. FEATURES & LABEL
# =========================
X = data["text"]
y = data["label"]

# =========================
# 4. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# 5. VECTORIZATION (TF-IDF)
# =========================
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# 6. TRAIN MODEL
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# =========================
# 7. PREDICTION
# =========================
y_pred = model.predict(X_test_vec)

# =========================
# 8. EVALUATION
# =========================
print("===== MODEL EVALUATION =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))

# =========================
# 9. CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# =========================
# 10. VISUALIZATION
# =========================
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()