import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import xgboost as xgb

# Modelin Pipeline içinde toplu veri (Series/DataFrame) olarak beklediği hatasız fonksiyon
import sys
def weekend_to_int(X):
    import pandas as pd
    # Eğer gelen veri bir DataFrame veya Series ise içindeki değerleri dönüştür
    if isinstance(X, (pd.DataFrame, pd.Series)):
        # "Evet", True veya 1 olanları 1 yap, kalanları 0 yap
        return X.astype(str).isin(['Evet', 'True', '1']).astype(int)
    # Eğer tek bir değer gelirse (Garanti olsun diye)
    return 1 if str(X) in ['Evet', 'True', '1'] else 0

# Streamlit'in ana modülüne bu akıllı fonksiyonu enjekte ediyoruz
import __main__
__main__.weekend_to_int = weekend_to_int
# Sayfa Genişlik ve Tema Ayarları
st.set_page_config(
    page_title="E-Ticaret Satın Alma Niyet Paneli",
    page_icon="📈",
    layout="wide"
)

# Kurumsal CSS Stilleri ile Kart Tasarımları
st.markdown("""
    <style>
    .main-title {
        font-size: 32px; font-weight: bold; color: #ffffff;
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        padding: 20px; border-radius: 12px; margin-bottom: 25px;
    }
    .sub-title { font-size: 14px; color: #cbd5e1; margin-top: -15px; }
    .manager-box {
        background-color: #1e293b; padding: 20px;
        border-radius: 12px; border-left: 5px solid #10b981; margin-bottom: 20px;
    }
    .metric-value { font-size: 48px; font-weight: bold; color: #10b981; }
    </style>
""", unsafe_allow_html=True)

# 1. MODEL YÜKLEME
def load_production_model():
    try:
        model_path = Path(__file__).resolve().parent / "best_model.joblib"
        if not model_path.exists():
            model_path = Path(__file__).resolve().parent / ".." / "models" / "best_model.joblib"
        if not model_path.exists():
            model_path = Path("models/best_model.joblib")
        return joblib.load(model_path)
    except Exception as e:
        return None

tuned_pipeline = load_production_model()

# Panelde gösterilecek özellik adları
FEATURE_LABELS = {
    'Administrative': 'Hesap sayfası sayısı',
    'Administrative_Duration': 'Hesap sayfası süresi',
    'Informational': 'Bilgi sayfası sayısı',
    'Informational_Duration': 'Bilgi sayfası süresi',
    'ProductRelated': 'Ürün sayfası sayısı',
    'ProductRelated_Duration': 'Ürün sayfası süresi',
    'BounceRates': 'Hemen çıkma oranı',
    'ExitRates': 'Siteden çıkma oranı',
    'PageValues': 'Sayfa değeri',
    'SpecialDay': 'Özel güne yakınlık',
    'OperatingSystems': 'İşletim sistemi',
    'Browser': 'Tarayıcı',
    'Region': 'Bölge',
    'TrafficType': 'Trafik kaynağı',
    'Month': 'Ay',
    'VisitorType': 'Ziyaretçi tipi',
    'Weekend': 'Hafta sonu',
}

# 2. TAHMİNİN AÇIKLAMASI
def explain_prediction(pipeline, data):
    """Her özelliğin bu tahmine etkisini modelin kendisinden (SHAP değerleri) hesaplar.

    Artı değer satın alma olasılığını yükseltir, eksi değer düşürür (log-odds).
    """
    preprocessor = pipeline.named_steps['preprocessor']
    classifier = pipeline.named_steps['classifier']
    transformed = preprocessor.transform(data)
    # Son sütun modelin başlangıç değeridir, bir özelliğe ait değildir
    contributions = classifier.get_booster().predict(
        xgb.DMatrix(np.asarray(transformed)), pred_contribs=True
    )[0][:-1]

    # Dönüştürülmüş sütunları ait oldukları özellikle eşleştiriyoruz (Month_Nov -> Month)
    owners = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'cat':
            encoder = transformer.named_steps['onehot']
            for column, categories in zip(columns, encoder.categories_):
                owners += [column] * len(categories)
        elif name != 'remainder':
            owners += list(columns)

    effects = pd.Series(contributions, index=owners).groupby(level=0).sum()
    return effects.rename(index=FEATURE_LABELS)

# Başlık Bölümü
st.markdown('<div class="main-title">📈 Çevrimiçi Alışveriş Yapanların Satın Alma Niyet Paneli</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Kurumsal Karar Destek Aracı | CRISP-DM Dağıtım Simülasyonu</div>', unsafe_allow_html=True)
st.markdown("---")

# Arayüz Yapısı
col_left, col_right = st.columns([1, 1.5])

with col_left:
    st.markdown("### 🔍 Oturum Özelliklerini Yönet")
    
    page_values = st.slider("Sayfa Değeri (PageValues)", 0.0, 360.0, 81.5, step=0.5)
    # Veri setinde bu iki oran en fazla %20
    bounce_rates = st.slider("Hemen Çıkma Oranı (%)", 0.0, 20.0, 5.0, step=0.5) / 100
    exit_rates = st.slider("Siteden Çıkma Oranı (%)", 0.0, 20.0, 5.0, step=0.5) / 100
    
    month = st.selectbox("Ziyaret Ayı", ["Nov", "May", "Dec", "Mar", "Oct", "June", "Jul", "Aug", "Sep", "Feb"])
    visitor_type = st.selectbox("Ziyaretçi Profili", ["Returning_Visitor", "New_Visitor", "Other"])
    weekend = st.selectbox("Hafta Sonu Ziyareti", ["Evet", "Hayır"])
    
    st.markdown("### 📂 Ek Oturum Bilgileri")
    admin_duration = st.number_input("Profil/Hesap Sayfalarında Geçirilen Süre (Sn)", min_value=0.0, value=0.0, step=1.0)
    st.caption("Diğer bilgiler sabit: 5 ürün sayfası, 100 saniye, bilgi sayfası yok.")

    # Robustness / Clipping
    pv_clipped = max(0.0, page_values)
    br_clipped = max(0.0, min(0.2, bounce_rates))
    er_clipped = max(0.0, min(0.2, exit_rates))

    # Model Veri Çerçevesi (Notebook'taki tam kolon listesi ve sırası garanti altına alındı)
    input_data = pd.DataFrame([{
        'Administrative': int(admin_duration > 0),
        'Administrative_Duration': admin_duration,
        'Informational': 0,
        'Informational_Duration': 0.0,
        'ProductRelated': 5,
        'ProductRelated_Duration': 100.0,
        'BounceRates': br_clipped,
        'ExitRates': er_clipped,
        'PageValues': pv_clipped,
        'SpecialDay': 0.0,
        'Month': month,
        'OperatingSystems': 2,
        'Browser': 2,
        'Region': 1,
        'TrafficType': 1,
        'VisitorType': visitor_type,
        'Weekend': True if weekend == "Evet" else False
    }])

with col_right:
    st.markdown("### 📊 Tahmin Raporu")
    
    if tuned_pipeline is None:
        st.error("Tahmin işlemi esnasında bir optimizasyon hatası oluştu, lütfen model dosyalarını kontrol edin.")
    else:
        try:
            # CANLI Tahmin Hesaplama
            probabilities = tuned_pipeline.predict_proba(input_data)[0]
            purchase_prob = probabilities[1] * 100
            
            # Sonuç Kutusu
            st.markdown(
                f'<div class="manager-box">'
                f'<h4>Satın Alma Olasılığı</h4>'
                f'<div class="metric-value">%{purchase_prob:.1f}</div>'
                f'</div>', 
                unsafe_allow_html=True
            )
            
            # Her özelliğin bu tahmine gerçek etkisi
            effects = explain_prediction(tuned_pipeline, input_data)
            strongest_up = effects.idxmax() if effects.max() > 0 else None
            strongest_down = effects.idxmin() if effects.min() < 0 else None

            # Olasılığa göre seçilen kural tabanlı not
            st.markdown("### 📝 Analist Notu")
            reasons = []
            if strongest_up:
                reasons.append(f"Olasılığı en çok yükselten bilgi: **{strongest_up}**.")
            if strongest_down:
                reasons.append(f"En çok düşüren bilgi: **{strongest_down}**.")
            reason_text = " ".join(reasons)

            if purchase_prob >= 70.0:
                st.success(
                    f"**Satın alma ihtimali yüksek.** {reason_text}\n\n"
                    f"**💡 Öneri:** İndirim gerekmeyebilir. Ücretsiz kargo gibi küçük bir teklif yeterli olabilir."
                )
            elif purchase_prob >= 30.0:
                st.warning(
                    f"**Ziyaretçi kararsız görünüyor.** {reason_text}\n\n"
                    f"**💡 Öneri:** Kupon için en uygun grup bu olabilir."
                )
            else:
                st.info(
                    f"**Satın alma ihtimali düşük.** {reason_text}\n\n"
                    f"**💡 Öneri:** Kupon bütçesini burada harcamak yerine e-posta kaydı veya ürün önerisi denenebilir."
                )

            # Tahmini en çok etkileyen özelliklerin grafiği
            st.markdown("---")
            st.markdown("### 🔍 Bu Tahmini Ne Etkiledi?")

            top_effects = effects.loc[effects.abs().sort_values(ascending=False).index[:6]].iloc[::-1]
            colors = ['#10b981' if value > 0 else '#ef4444' for value in top_effects]

            fig, ax = plt.subplots(figsize=(8, 3.5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#1e293b')
            ax.barh(top_effects.index, top_effects.values, color=colors, edgecolor='white', height=0.5)
            ax.axvline(0, color='white', linewidth=0.8)
            ax.tick_params(colors='white', labelsize=10)
            ax.xaxis.grid(True, linestyle='--', alpha=0.3, color='white')
            ax.set_title("Yeşil olasılığı yükseltir, kırmızı düşürür", color='white', fontsize=11, pad=12)

            for spine in ax.spines.values():
                spine.set_visible(False)

            st.pyplot(fig)
            plt.close(fig)
            st.caption("Değerler modelin kendisinden hesaplanır (SHAP, log-odds).")

        except Exception as e:
            st.error("Tahmin hesaplanırken bir hata oluştu.")
            st.exception(e)