import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income"
]

df = pd.read_csv(
    "adult.data.txt",
    names=columns,
    sep=",",
    skipinitialspace=True
)

print("Orijinal Veri Boyutu:", df.shape)

# EKSİK VERİ TEMİZLEME

df.replace("?", np.nan, inplace=True)

print("\nEksik Değer Sayıları:")
print(df.isnull().sum())

df.dropna(inplace=True)

print("\n========== VERİ SETİ BİLGİLERİ ==========")
print(df.info())

print("\n========== İSTATİSTİKSEL ÖZET ==========")
print(df.describe())

print("\nTemizleme Sonrası Veri Boyutu:", df.shape)


df["income"] = df["income"].apply(
    lambda x: 1 if x == ">50K" else 0
)

print("\nSınıf Dağılımı:")
print(df["income"].value_counts())

# SINIF DAĞILIM GRAFİĞİ

plt.figure(figsize=(6,4))

sns.countplot(
    x="income",
    data=df
)

plt.title("Income Sınıf Dağılımı")
plt.xlabel("Income")
plt.ylabel("Frekans")

plt.savefig("income_sinif_dagilimi.png", dpi=300, bbox_inches='tight')
plt.close()


numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sayısal Değişkenler Korelasyon Matrisi")

plt.savefig("korelasyon_matrisi.png", dpi=300, bbox_inches='tight')
plt.close()

# ONE HOT ENCODING

categorical_cols = df.select_dtypes(
    include=["object"]
).columns

df_encoded = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True
)

print("\nEncoded Veri Boyutu:")
print(df_encoded.shape)

df_sampled, _ = train_test_split(
    df_encoded,
    train_size=10000,
    stratify=df_encoded["income"],
    random_state=42
)

# X ve Y AYIR

X = df_sampled.drop("income", axis=1)
y = df_sampled["income"]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# STANDARD SCALER

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nEğitim Boyutu:", X_train_scaled.shape)
print("Test Boyutu:", X_test_scaled.shape)

param_grid = {
    "C": [1, 10],
    "gamma": ["scale", 0.01]
}

grid_search = GridSearchCV(
    estimator=SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42
    ),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

print("\nEn iyi parametreler aranıyor...")

grid_search.fit(
    X_train_scaled,
    y_train
)

print("\nEn İyi Parametreler:")
print(grid_search.best_params_)

print(
    "En İyi Cross Validation F1 Skoru:",
    round(grid_search.best_score_, 4)
)

# EN İYİ MODEL

best_svm = grid_search.best_estimator_

# TAHMİN

y_pred = best_svm.predict(X_test_scaled)

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

sensitivity = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

cm = confusion_matrix(
    y_test,
    y_pred
)

TN, FP, FN, TP = cm.ravel()

specificity = TN / (TN + FP)

print("\n========== SONUÇLAR ==========")

print(f"Accuracy    : %{accuracy*100:.2f}")
print(f"Precision   : %{precision*100:.2f}")
print(f"Sensitivity : %{sensitivity*100:.2f}")
print(f"Specificity : %{specificity*100:.2f}")
print(f"F1 Score    : %{f1*100:.2f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

plt.figure(figsize=(7,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["<=50K", ">50K"],
    yticklabels=["<=50K", ">50K"]
)

plt.title("Confusion Matrix")

plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek")

plt.savefig("svm_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()

# ROC CURVE HESAPLAMA

y_prob = best_svm.predict_proba(
    X_test_scaled
)[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

roc_auc = auc(
    fpr,
    tpr
)

# ROC CURVE

plt.figure(figsize=(8,6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.3f}"
)

plt.plot(
    [0,1],
    [0,1],
    "r--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title(
    f"ROC Curve (AUC = {roc_auc:.3f})"
)

plt.legend()

plt.savefig("svm_roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()

print(f"\nROC-AUC Skoru: {roc_auc:.4f}")

results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Sensitivity",
        "Specificity",
        "F1 Score",
        "ROC-AUC"
    ],
    "Value": [
        round(accuracy, 4),
        round(precision, 4),
        round(sensitivity, 4),
        round(specificity, 4),
        round(f1, 4),
        round(roc_auc, 4)
    ]
})

print("\n========== PERFORMANS TABLOSU ==========")
print(results)



