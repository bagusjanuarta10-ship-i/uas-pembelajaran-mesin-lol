import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# 1. Konfigurasi & Seed
SEED = 42
DATA_PATH = "data/high_diamond_ranked_10min.csv"
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 2. Load Dataset
df = pd.read_csv(DATA_PATH)
print(f"Total data: {df.shape[0]} baris, {df.shape[1]} kolom")

# 3. Preprocessing (lanjutan UTS)
# Hapus gameId karena hanya ID unik, bukan fitur prediktif
X = df.drop(columns=["gameId", "blueWins"])
y = df["blueWins"]

# Split 80% Train, 20% Test dengan stratify agar proporsi kelas tetap seimbang
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Fit StandardScaler HANYA pada data train (mencegah data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Training Model Utama: Logistic Regression
lr_model = LogisticRegression(random_state=SEED, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

# 5. Training Model Pembanding: Random Forest (Ensemble Bagging)
rf_model = RandomForestClassifier(n_estimators=100, random_state=SEED)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)

# 6. Evaluasi & Perbandingan Model
def print_metrics(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n=== Evaluasi {name} ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=["Kalah (0)", "Menang (1)"]))
    return [acc, prec, rec, f1]

skor_lr = print_metrics("Logistic Regression (Model Utama)", y_test, y_pred_lr)
skor_rf = print_metrics("Random Forest (Pembanding)", y_test, y_pred_rf)

# 7A. Grafik 1: Confusion Matrix (Logistic Regression)
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Prediksi Kalah (0)", "Prediksi Menang (1)"],
    yticklabels=["Aktual Kalah (0)", "Aktual Menang (1)"],
)
plt.title("Confusion Matrix - Logistic Regression")
plt.ylabel("Aktual")
plt.xlabel("Prediksi")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_lr.png", dpi=150)
plt.close()
print("Grafik 1 tersimpan di: outputs/confusion_matrix_lr.png")

# 7B. Grafik 2: Perbandingan Metrik (Logistic Regression vs Random Forest)
metrik_nama = ["Accuracy", "Precision", "Recall", "F1-Score"]
lr_persen = [s * 100 for s in skor_lr]
rf_persen = [s * 100 for s in skor_rf]
x = list(range(len(metrik_nama)))
lebar = 0.36

fig, ax = plt.subplots(figsize=(7.5, 4.8))
bar_lr = ax.bar([i - lebar / 2 for i in x], lr_persen, width=lebar, label="Logistic Regression", color="#2563EB")
bar_rf = ax.bar([i + lebar / 2 for i in x], rf_persen, width=lebar, label="Random Forest", color="#64748B")

ax.bar_label(bar_lr, fmt="%.2f%%", padding=3, fontsize=8.5)
ax.bar_label(bar_rf, fmt="%.2f%%", padding=3, fontsize=8.5)

ax.set_xticks(x)
ax.set_xticklabels(metrik_nama)
ax.set_ylim(0, 95)
ax.set_ylabel("Skor (%)")
ax.set_title("Perbandingan Performa Logistic Regression vs Random Forest")
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("outputs/perbandingan_model.png", dpi=150)
plt.close()
print("Grafik 2 tersimpan di: outputs/perbandingan_model.png")

# 7C. Grafik 3: 10 Fitur Paling Berpengaruh (Logistic Regression)
koef_df = pd.DataFrame({
    "Fitur": X.columns,
    "Koefisien": lr_model.coef_[0],
})
top10 = koef_df.reindex(koef_df["Koefisien"].abs().sort_values(ascending=False).index).head(10)
top10 = top10.sort_values("Koefisien")

warna = ["#DC2626" if k < 0 else "#2563EB" for k in top10["Koefisien"]]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top10["Fitur"], top10["Koefisien"], color=warna)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Nilai Koefisien (Biru: Dukung Menang | Merah: Dukung Kalah)")
ax.set_title("10 Fitur Paling Berpengaruh - Logistic Regression")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("outputs/fitur_utama_lr.png", dpi=150)
plt.close()
print("Grafik 3 tersimpan di: outputs/fitur_utama_lr.png")

# 8. Ambil 3 Contoh Prediksi (2 Benar, 1 Salah) untuk Analisis Laporan
hasil_df = X_test[["blueGoldDiff", "blueExperienceDiff", "blueKills", "redKills"]].copy()
hasil_df["Aktual"] = y_test.values
hasil_df["Prediksi"] = y_pred_lr
hasil_df["Prob_Menang"] = y_prob_lr.round(4)

benar = hasil_df[hasil_df["Aktual"] == hasil_df["Prediksi"]].head(2)
salah = hasil_df[hasil_df["Aktual"] != hasil_df["Prediksi"]].head(1)
contoh_3 = pd.concat([benar, salah])

print("\n=== 3 Contoh Prediksi (2 Benar, 1 Salah) ===")
print(contoh_3.to_string())

# 9. Simpan Model & Scaler agar bisa dipakai untuk data baru
joblib.dump(lr_model, "models/logistic_regression_lol.joblib")
joblib.dump(scaler, "models/scaler_lol.joblib")
print("\nModel dan Scaler berhasil disimpan di folder 'models/'!")