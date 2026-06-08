#  SVM ile Adult Income Sınıflandırma Projesi

Bu proje, UCI Machine Learning Repository üzerinde bulunan ünlü **Adult Income (Census Income)** veri setini kullanarak, bireylerin demografik ve sosyo-ekonomik özelliklerine göre yıllık gelirlerinin `>50K` veya `<=50K` olup olmadığını tahmin etmeyi amaçlayan bir veri madenciliği çalışmasıdır.

Model mimarisi olarak **Support Vector Machine (SVM)** algoritması tercih edilmiş ve hiperparametre optimizasyonu gerçekleştirilmiştir.



## Kullanılan Teknolojiler ve Kütüphaneler

* **Programlama Dili:** Python 3
* **Veri Analizi & Ön İşleme:** `pandas`, `numpy`, `scikit-learn`
* **Veri Görselleştirme:** `matplotlib`, `seaborn`
* **Model:** `SVC (C-Support Vector Classification)` ile RBF Kernel



## Proje Adımları ve Metodoloji

1. **Veri Temizleme:** Veri setindeki eksik ve belirsiz (`?`) değerler tespit edilerek temizlenmiş, satır sayısı 30,162'ye optimize edilmiştir.
2. **Öznitelik Mühendisliği:** Kategorik değişkenler `One-Hot Encoding` ile sayısal forma dönüştürülmüş ve 97 özniteliğe ulaşılmıştır.
3. **Veri Ölçeklendirme:** Mesafe tabanlı SVM algoritmasının kararlı çalışması için `StandardScaler` ile normalizasyon yapılmıştır.
4. **Veri Örnekleme & Dengeleme:** Hesaplama maliyetini düşürmek adına hedef değişken dağılımı korunarak (`stratify`) 10.000 örneklem seçilmiş; `%80 Eğitim / %20 Test` olarak bölünmüştür. Sınıf dengesizliği `class_weight="balanced"` ile çözülmüştür.
5. **Hiperparametre Optimizasyonu:** `GridSearchCV` ve 5-Fold Cross Validation kullanılarak en optimum parametreler (`C: 10`, `gamma: 0.01`) bulunmuştur.


## Model Performans Sonuçları

En iyi parametrelerle yapılandırılan SVM modelinin test seti üzerindeki nihai sonuçları şu şekildedir:

| Metrik | Başarım Oranı |
| :--- | :---: |
| **Accuracy (Doğruluk)** | %80.65 |
| **Precision (Kesinlik)** | %57.78 |
| **Sensitivity (Recall / Duyarlılık)** | **%82.73** |
| **Specificity (Özgünlük)** | %79.96 |
| **F1-Score** | **%68.04** |
| **ROC-AUC Skoru** | **0.8872** |

### Temel Çıkarım
Modelde uygulanan dengeli ağırlıklandırma stratejisi sayesinde, azınlıkta olan yüksek gelirli sınıfı yakalama başarısı (**Recall: %82.73**) üst düzeye çıkarılmış ve literatürdeki benzer çalışmalara karşı belirgin bir üstünlük sağlanmıştır.



## Klasör Yapısı

* `adult_svm.py` -> Projenin tüm veri işleme, eğitim ve test kodları.
* `income_sinif_dagilimi.png` -> Hedef değişkenin frekans dağılım grafiği.
* `korelasyon_matrisi.png` -> Sayısal değişkenlerin ısı haritası.
* `svm_confusion_matrix.png` -> Modelin tahmin başarı matrisi.
* `svm_roc_curve.png` -> Sınıflandırma eşiği ve AUC performans grafiği.
* `README.md` -> Proje açıklama dokümanı.
