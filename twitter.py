import streamlit as st
import pandas as pd
import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Sayfa yapılandırması
st.set_page_config(page_title="Twitter Duygu Analizi", page_icon="🐦")

@st.cache_resource
def load_vader():
    nltk.download('vader_lexicon')
    return SentimentIntensityAnalyzer()

sia = load_vader()

st.title("🐦 Twitter Duygu Analizi Uygulaması")
st.markdown("Bir tweet girin ve analiz sonucunu anında görün!")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text) # Linkleri kaldır
    text = re.sub(r'[^a-z\s]', '', text) # Sadece harfler
    return text

user_input = st.text_area("Analiz edilecek metni buraya yazın (İngilizce):", "")

if st.button("Analiz Et"):
    if user_input:
        cleaned_text = clean_text(user_input)
        scores = sia.polarity_scores(cleaned_text)
        
        # Sonuçları görselleştirme
        col1, col2, col3 = st.columns(3)
        col1.metric("Pozitif", f"{round(scores['pos']*100, 1)}%")
        col2.metric("Nötr", f"{round(scores['neu']*100, 1)}%")
        col3.metric("Negatif", f"{round(scores['neg']*100, 1)}%")
        
        # Genel Karar
        if scores['compound'] >= 0.05:
            st.success("Sonuç: Pozitif 😊")
        elif scores['compound'] <= -0.05:
            st.error("Sonuç: Negatif 😠")
        else:
            st.warning("Sonuç: Nötr 🙂")
    else:
        st.info("Lütfen bir metin girin.")

st.divider()
st.caption("Bu uygulama NLTK VADER kütüphanesi kullanılarak hazırlanmıştır.")