# Bitki Hastalıkları Sınıflandırma Projesi (Plant Disease Classification Project)

## Proje Tanımı ve Amacı
Bu proje, derin öğrenme ve görüntü işleme teknikleri kullanılarak çeşitli bitkilerin (domates, patates, biber vb.) yaprak görüntülerinden hastalık tespiti ve sınıflandırması yapmayı amaçlamaktadır. Modelin eğitimi ve testi için literatürde sıkça tercih edilen **PlantVillage** ve **PlantDoc** veri setleri bir arada kullanılarak toplamda 43.843 adet yaprak görüntüsü derlenmiş ve sağlıklı/hastalıklı olmak üzere toplam 17 farklı bitki durumu (sınıf) modellenmiştir. Tarımsal verimliliği artırmak ve hastalıkları erken tespit etmek için bir çözüm sunar.

## Proje Özeti ve Performans
Proje, PlantVillage ve PlantDoc veri setlerinin birleşiminden oluşan 17 sınıflık geniş bitki veri seti üzerinde **MobileNetV2** tabanlı bir Transfer Öğrenme (Transfer Learning) yaklaşımıyla gerçekleştirilmiştir. Veri seti, aşırı ezberlemeyi (overfitting) önlemek amacıyla dikkatlice bölünmüş ve özel Dropout katmanları eklenerek modelin genelleme başarısı artırılmıştır. Görüntüler eğitim sürecini hızlandırmak için 128x128 piksel boyutlarında işlenmiştir.

## Kullanılan Teknolojiler
- **Programlama Dili:** Python 3
- **Derin Öğrenme & Makine Öğrenmesi:** TensorFlow, Keras, Scikit-learn
- **Veri İşleme:** Pandas, NumPy
- **Görselleştirme:** Matplotlib, Seaborn
- **Çalışma Ortamı:** Jupyter Notebook

## Mimari
Model, hesaplama maliyeti düşük ve mobil/uç cihazlara (edge devices) uygunluğu ile bilinen, önceden eğitilmiş (pre-trained) **MobileNetV2** mimarisi üzerine inşa edilmiştir.
- **Temel Model (Base Model):** MobileNetV2 (ImageNet ağırlıklarıyla dondurulmuş - `trainable=False`)
- **Giriş Boyutu (Input Shape):** (128, 128, 3)
- **Özel Katmanlar (Custom Head):**
  - `GlobalAveragePooling2D()`: Düzleştirme (Flatten) yerine özellik haritalarını daha iyi özetleyen katman.
  - `Dense(256, activation='relu')`: Kapasiteyi artırmak için 256 nöronlu gizli katman.
  - `Dropout(0.5)`: %50'lik Dropout oranı ile aşırı öğrenmeyi (overfitting) engelleme.
  - `Dense(17, activation='softmax')`: 17 sınıf için olasılık üreten son karar katmanı.

## Sistem Mimarisi ve Eğitim Stratejisi
Sistem veri ön işleme, model eğitimi ve test aşamalarından oluşur.
- **Veri Paylaştırma:** Tüm veri %80 Eğitim (Train) ve %20 Test (Test) olarak stratify (sınıf dengesini koruyarak) yöntemiyle bölünmüştür. Eğitim seti ayrıca kendi içerisinde validation (doğrulama) işlemi için %20 oranında ayrılmıştır (`validation_split=0.2`).
- **Görüntü Zenginleştirme (Data Generator):** `ImageDataGenerator` kullanılarak görüntüler `1./255` ile normalize edilmiştir.
- **Optimizasyon:** `Adam` optimizasyon algoritması ve `categorical_crossentropy` kayıp (loss) fonksiyonu tercih edilmiştir.
- **Öğrenme Hızı Dengeleyici (Callback):** `ReduceLROnPlateau` kullanılarak; model eğer 2 epoch boyunca doğrulama kaybında (`val_loss`) iyileşme göstermezse, hedeften sapmamak için öğrenme oranını (learning rate) 0.5 faktörü oranında düşürmektedir (Minimum lr: `0.00001`).
- **Eğitim Döngüsü:** Model toplamda 12 epoch ve 32 batch size büyüklüğünde eğitilmiştir.

## Test ve Tahmin Sonuçları
Eğitim sonucunda modelin gerçek hayat performansı Test seti (`test_generator`) kullanılarak ölçülmektedir. 
- **Sınıf Bazlı Performans Raporu (Classification Report):** Tüm sınıflar için Precision (Kesinlik), Recall (Duyarlılık) ve F1-Score metrikleri `scikit-learn` kullanılarak analiz edilir.
- **Karmaşıklık Matrisi (Confusion Matrix):** Gerçek sınıflar ile tahmin edilen sınıflar arasındaki ilişkiyi görselleştirmek adına Seaborn kütüphanesi yardımıyla bir ısı haritası (heatmap) oluşturulmuştur. Bu sayede modelin hangi bitki hastalıklarını birbiriyle karıştırdığı detaylı olarak saptanabilmektedir.

![Karmaşıklık Matrisi](assets/karmasiklik_matris.png)

## Eğitim Logları
Eğitim sırasında `model.fit()` işlemi üzerinden epoch başına alınan loss (kayıp) ve accuracy (doğruluk) değerleri `history` nesnesi içerisinde tutulmaktadır.

**Aşama 1: İlk Eğitim (12 Epoch)**  
Model ilk aşamada 12 epoch boyunca eğitilmiştir.  
![12 Epochluk Eğitim Sonucu](assets/epoch1.png)

**Aşama 2: İnce Ayar (Fine-Tuning - 6 Epoch)**  
Doğruluk yüzdesinin artırılması için modele ince ayar (fine-tuning) çekilmiş ve 6 epoch daha eğitilmiştir.  
![6 Epochluk İnce Ayar Sonucu](assets/epoch2.png)

**Eğitim ve Validasyon Grafikleri:**  
Modelin her adımındaki Train Accuracy ve Validation Accuracy değerleri çizgi grafiğine aktarılmıştır. Benzer şekilde Train Loss ve Validation Loss değerleri incelenerek modelin aşırı öğrenmeye (overfitting) gidip gitmediği grafiksel olarak takip edilmiştir.  
![Eğitim ve Validasyon Grafiği](assets/egitim_validasyon.png)

## Hastalık Teşhis Örnekleri
Modelin son halinde test verileri üzerinden yapılan örnek hastalık teşhis (tahmin) sonuçları aşağıda görülmektedir.

![Hastalık Teşhis Sonuçları](assets/hastalik_teshis.png)

---
**Not:** Bu README.md dosyası, projenin Jupyter Notebook dosyasındaki yapılandırmalar ve mimari referans alınarak oluşturulmuştur. Eğitimi başlatmak ve sonuç/log çıktılarını elde etmek için internet bağlantısı olan bir ortamda (Kaggle ayarlarında "Internet" aktif edilerek) hücrelerin baştan sona çalıştırılması gerekmektedir.
