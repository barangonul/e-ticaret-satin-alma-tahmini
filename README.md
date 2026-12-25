# E-Ticaret Satın Alma Tahmini

Bir ziyaretçinin alışveriş sitesindeki davranışına bakarak satın alma yapıp yapmayacağını tahmin eden makine öğrenmesi projesi. Yönetim Bilişim Sistemleri bölümünde final çalışması olarak hazırlandı.

Projede iki parça var:

- **Not defteri:** Veri inceleme, veri hazırlama, 10 modelin karşılaştırılması ve sonuçların yorumlanması.
- **Streamlit uygulaması:** Girilen oturum bilgilerine göre satın alma olasılığını ve bu tahmini en çok etkileyen özellikleri gösteren küçük bir panel.

![Tahmin paneli](docs/panel.png)

## İş sorusu

Bir sitenin ziyaretçilerinin çoğu bir şey almadan çıkar. Kimin almaya yakın olduğu bilinirse kampanya ve kupon bütçesi daha doğru kişilere ayrılabilir. Bu veri setinde oturumların yalnızca %15,5'i satın almayla bitiyor.

## Veri

[Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q) (UCI Machine Learning Repository, C. Sakar ve Y. Kastro, CC BY 4.0).

- 12.330 oturum, 17 özellik ve 1 hedef sütun (`Revenue`)
- Eksik değer yok
- İçinde kişi adı veya iletişim bilgisi yok

## Yöntem

```mermaid
flowchart LR
    A[Veri inceleme] --> B[Eğitim %80 / Test %20]
    B --> C[Ön işleme]
    C --> D[10 modeli karşılaştırma]
    D --> E[En iyi modele ince ayar]
    E --> F[SHAP ile yorumlama]
    E --> G[Streamlit paneli]
```

- Sayısal sütunlarda `RobustScaler`, kategorilerde `OneHotEncoder` kullanıldı.
- Ön işleme, modelle aynı `Pipeline` içinde. Böylece test verisi eğitime karışmıyor.
- Veri dengesiz olduğu için modeller doğruluğa göre değil, F1 puanına göre sıralandı.

## Sonuçlar

Test verisinde (2.466 oturum) ilk beş model:

| Model | Doğruluk | Kesinlik | Duyarlılık | F1 |
|---|---:|---:|---:|---:|
| **XGBoost** | 0,904 | 0,732 | 0,599 | **0,659** |
| Gradient Boosting | 0,901 | 0,723 | 0,589 | 0,649 |
| LightGBM | 0,898 | 0,704 | 0,592 | 0,643 |
| AdaBoost | 0,897 | 0,700 | 0,581 | 0,635 |
| Random Forest | 0,901 | 0,745 | 0,550 | 0,633 |

Uygulamanın kullandığı ince ayarlı XGBoost modeli: F1 **0,645**, ROC-AUC **0,929**. Testteki 382 alıcının 224'ünü yakalıyor.

| | Tahmin: almaz | Tahmin: alır |
|---|---:|---:|
| **Gerçekte almadı** | 1.995 | 89 |
| **Gerçekte aldı** | 158 | 224 |

### Sonuçlardan öğrenilenler

- **En belirleyici bilgi `PageValues`.** Değeri 0'dan büyük olan oturumların %56'sı, 0 olanların yalnızca %4'ü satın almayla bitiyor.
- **Basit bir kural da güçlü.** Yalnızca "`PageValues` 0'dan büyükse alır" demek F1'de 0,649 veriyor, yani modele çok yakın. Modelin farkı kesinlikte: 0,716'ya karşı 0,555. Kural ise daha çok alıcı yakalıyor (0,780'e karşı 0,586).
- **İnce ayar test sonucunu iyileştirmedi.** F1 0,659'dan 0,645'e indi.

## Kurulum ve çalıştırma

Python 3.12 veya üstü önerilir. Proje Python 3.14.3 ile denendi.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Paneli açmak için:

```bash
streamlit run app/streamlit_app.py
```

Analizi görmek için `final_analysis.ipynb` dosyasını Jupyter veya VS Code ile aç.

## Dosyalar

```text
├── app/streamlit_app.py            Tahmin paneli
├── models/best_model.joblib        Eğitilmiş model (ön işleme dahil)
├── docs/panel.png                  Ekran görüntüsü
├── final_analysis.ipynb            Analiz ve modelleme
├── online_shoppers_intention.csv   Veri seti
├── Dockerfile
└── requirements.txt
```

## Bilinen sınırlar

- `PageValues`, geçmiş satışlardan hesaplanan bir ölçü. Gerçek kullanımda bu bilginin satın almadan önce hazır olup olmadığı kontrol edilmeli.
- Modeller test verisine bakılarak seçildi. Bu yüzden gerçek başarı biraz daha düşük çıkabilir.
- Panelde her bilgi girilemiyor. Ürün sayfası sayısı, tarayıcı ve bölge gibi alanlar sabit değerlerle dolduruluyor.
- Paneldeki öneriler olasılık aralığına göre seçilen hazır metinler. Kampanyaların gerçekten işe yaradığı ölçülmedi.
- `Dockerfile` henüz denenmedi.

## Ekip

Bu proje bir grup çalışmasıdır:

- Baran Gönül
- Faruk Karakaş
- Umut Bektaş
- Emir Özel
- Burak Soydan

## Yapay zekâ desteği

Paneldeki açıklama grafiği, son düzeltmeler ve bu README, Claude Code yardımıyla hazırlandı.
