import os
import re
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
from pysentimiento import create_analyzer

# Configuración general de la página
st.set_page_config(page_title="Análisis de Sentimientos YouTube Pro", page_icon="📊", layout="wide")

DEFAULT_VIDEO_URL = "https://youtu.be/vQjNyUr0jiI?si=AOImNYEiTFQV5xeR"
CSV_RESPALDO = "comentarios_procesados.csv"

STOPWORDS_COMUNES = [
    "de", "la", "que", "el", "en", "y", "a", "los", "un", "una", "con", "no", "es",
    "para", "mi", "se", "del", "al", "lo", "este", "por", "las", "como", "más", "pero",
    "sus", "le", "ya", "o", "fue", "ha", "sí", "porque", "esta", "son", "entre", "cuando",
    "muy", "sin", "sobre", "también", "me", "hasta", "hay", "donde", "quien", "desde",
    "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso",
    "the", "and", "to", "of", "a", "is", "in", "it", "this", "that", "for", "on", "with"
]

# Cargar modelos preentrenados en caché (Sentimiento y Emociones)
@st.cache_resource
def cargar_modelos():
    sentiment_analyzer = create_analyzer(task="sentiment", lang="es")
    emotion_analyzer = create_analyzer(task="emotion", lang="es")
    return sentiment_analyzer, emotion_analyzer

def limpiar_texto(texto):
    texto = str(texto)
    texto = re.sub(r'http\S+|www\.\S+', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def parse_votes(v):
    v = str(v).strip().upper()
    if 'K' in v:
        return int(float(v.replace('K', '')) * 1000)
    if 'M' in v:
        return int(float(v.replace('M', '')) * 1000000)
    return int(v) if v.isdigit() else 0

@st.cache_data(show_spinner=False)
def procesar_video(url, max_comentarios=300):
    downloader = YoutubeCommentDownloader()
    raw = []
    for i, c in enumerate(downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)):
        raw.append(c)
        if i + 1 >= max_comentarios:
            break

    if not raw:
        return pd.DataFrame()

    df = pd.DataFrame(raw)[['cid', 'author', 'text', 'votes', 'time', 'reply']].copy()
    df.dropna(subset=['text'], inplace=True)
    df.drop_duplicates(subset=['cid'], inplace=True)
    df['text_clean'] = df['text'].apply(limpiar_texto)
    df = df[df['text_clean'].str.len() >= 3]
    df.drop_duplicates(subset=['text_clean'], inplace=True)
    df['likes'] = df['votes'].apply(parse_votes)
    df.reset_index(drop=True, inplace=True)

    sentiment_analyzer, emotion_analyzer = cargar_modelos()
    textos = df['text_clean'].tolist()

    # Inferencia de sentimiento
    preds_sent = sentiment_analyzer.predict(textos)
    mapa_sent = {'POS': 'Positivo', 'NEU': 'Neutral', 'NEG': 'Negativo'}
    df['sentimiento'] = [p.output for p in preds_sent]
    df['sentimiento_label'] = df['sentimiento'].map(mapa_sent)
    df['prob_POS'] = [round(p.probas['POS'], 4) for p in preds_sent]
    df['prob_NEU'] = [round(p.probas['NEU'], 4) for p in preds_sent]
    df['prob_NEG'] = [round(p.probas['NEG'], 4) for p in preds_sent]
    df['confianza'] = df[['prob_POS', 'prob_NEU', 'prob_NEG']].max(axis=1)

    # Inferencia de emoción específica
    preds_emo = emotion_analyzer.predict(textos)
    mapa_emo = {
        'joy': 'Alegría', 'sadness': 'Tristeza', 'anger': 'Enojo',
        'surprise': 'Sorpresa', 'disgust': 'Disgusto', 'fear': 'Miedo', 'others': 'Otra / Neutral'
    }
    df['emocion'] = [mapa_emo.get(p.output, p.output) for p in preds_emo]

    # Métrica de Impacto Emocional ponderado por likes
    df['impacto_emocional'] = (df['confianza'] * (df['likes'] + 1)).round(2)
    return df

def obtener_ngrams(serie_textos, n=2, top_k=10):
    textos_validos = [t for t in serie_textos.dropna() if len(t.split()) >= n]
    if not textos_validos:
        return pd.DataFrame(columns=['Frase', 'Frecuencia'])
    vec = CountVectorizer(ngram_range=(n, n), stop_words=STOPWORDS_COMUNES)
    try:
        bag = vec.fit_transform(textos_validos)
        sum_words = bag.sum(axis=0)
        words_freq = [(word, int(sum_words[0, idx])) for word, idx in vec.vocabulary_.items()]
        words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)[:top_k]
        return pd.DataFrame(words_freq, columns=['Frase', 'Frecuencia'])
    except ValueError:
        return pd.DataFrame(columns=['Frase', 'Frecuencia'])

# Interfaz principal
st.title("📊 Pipeline Avanzado de Análisis de Sentimientos en YouTube")
st.markdown("Extracción real de comentarios, NLP con **RoBERTa (`pysentimiento`)**, detección de emociones, N-gramas e impacto ponderado.")

# Barra lateral
st.sidebar.header("⚙️ Configuración del Pipeline")
video_url = st.sidebar.text_input("URL del video de YouTube:", value=DEFAULT_VIDEO_URL)
limite = st.sidebar.slider("Máximo de comentarios a extraer:", min_value=50, max_value=1000, value=250, step=50)
usar_csv = st.sidebar.checkbox("Usar CSV preprocesado si está disponible (carga rápida)", value=True)

# Carga de datos (respaldo rápido CSV o extracción en vivo)
if usar_csv and video_url == DEFAULT_VIDEO_URL and os.path.exists(CSV_RESPALDO):
    df = pd.read_csv(CSV_RESPALDO)
    if 'impacto_emocional' not in df.columns:
        df['impacto_emocional'] = (df['confianza'] * (df['likes'] + 1)).round(2)
    if 'emocion' not in df.columns:
        df['emocion'] = 'No calculada'
    st.sidebar.success("Cargado desde comentarios_procesados.csv")
else:
    with st.spinner("Extrayendo comentarios reales y ejecutando modelos Transformer..."):
        try:
            df = procesar_video(video_url, max_comentarios=limite)
        except Exception as e:
            st.error(f"Error al procesar el video: {e}")
            st.stop()

if df.empty:
    st.warning("No se encontraron comentarios disponibles para este video.")
    st.stop()

# Filtros interactivos
st.sidebar.header("🔍 Filtros de Escenario")
sentimientos_sel = st.sidebar.multiselect(
    "Filtrar por sentimiento:",
    options=["Positivo", "Neutral", "Negativo"],
    default=["Positivo", "Neutral", "Negativo"]
)
confianza_min = st.sidebar.slider("Confianza mínima del modelo:", 0.0, 1.0, 0.50, 0.05)
palabra_clave = st.sidebar.text_input("Buscar palabra clave en comentarios:")

df_filtrado = df[
    (df['sentimiento_label'].isin(sentimientos_sel)) &
    (df['confianza'] >= confianza_min)
]
if palabra_clave:
    df_filtrado = df_filtrado[df_filtrado['text_clean'].str.contains(palabra_clave, case=False, na=False)]

# KPIs principales
col1, col2, col3, col4 = st.columns(4)
col1.metric("Comentarios Analizados", len(df_filtrado))
pct_pos = (df_filtrado['sentimiento_label'] == 'Positivo').mean() * 100 if len(df_filtrado) else 0
pct_neg = (df_filtrado['sentimiento_label'] == 'Negativo').mean() * 100 if len(df_filtrado) else 0
col2.metric("% Positivos", f"{pct_pos:.1f}%")
col3.metric("% Negativos", f"{pct_neg:.1f}%")
col4.metric("Confianza Media", f"{df_filtrado['confianza'].mean():.1%}" if len(df_filtrado) else "0%")

st.divider()

# Fila 1 de gráficas: Distribución de sentimientos + Desglose de emociones
c1, c2 = st.columns(2)
colores = {'Positivo': '#2ecc71', 'Neutral': '#95a5a6', 'Negativo': '#e74c3c'}
orden = ['Positivo', 'Neutral', 'Negativo']

with c1:
    st.subheader("Distribución de Sentimientos")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    conteo = df_filtrado['sentimiento_label'].value_counts().reindex(orden, fill_value=0)
    bars = ax1.bar(conteo.index, conteo.values, color=[colores[k] for k in orden])
    ax1.set_ylabel("Cantidad de comentarios")
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 0.5, str(int(h)), ha='center', fontweight='bold')
    st.pyplot(fig1)

with c2:
    st.subheader("Emociones Detectadas en la Audiencia")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    conteo_emo = df_filtrado['emocion'].value_counts()
    sns.barplot(x=conteo_emo.values, y=conteo_emo.index, palette="viridis", ax=ax2)
    ax2.set_xlabel("Cantidad de comentarios")
    ax2.set_ylabel("Emoción")
    st.pyplot(fig2)

st.divider()

# Fila 2: Nubes de palabras segmentadas (Positivos vs Negativos)
st.subheader("☁️ Contraste de Vocabulario: Positivos vs. Negativos")
wc_col1, wc_col2 = st.columns(2)
stop_set = set(STOPWORDS_COMUNES)

with wc_col1:
    st.markdown("**Comentarios Positivos**")
    txt_pos = " ".join(df_filtrado[df_filtrado['sentimiento_label'] == 'Positivo']['text_clean'].dropna())
    if txt_pos.strip():
        wc_pos = WordCloud(width=600, height=300, background_color="white", stopwords=stop_set, colormap="Greens", min_font_size=10).generate(txt_pos)
        fig_p, ax_p = plt.subplots(figsize=(6, 3))
        ax_p.imshow(wc_pos, interpolation="bilinear")
        ax_p.axis("off")
        st.pyplot(fig_p)
    else:
        st.info("Sin suficientes comentarios positivos para generar nube.")

with wc_col2:
    st.markdown("**Comentarios Negativos**")
    txt_neg = " ".join(df_filtrado[df_filtrado['sentimiento_label'] == 'Negativo']['text_clean'].dropna())
    if txt_neg.strip():
        wc_neg = WordCloud(width=600, height=300, background_color="white", stopwords=stop_set, colormap="Reds", min_font_size=10).generate(txt_neg)
        fig_n, ax_n = plt.subplots(figsize=(6, 3))
        ax_n.imshow(wc_neg, interpolation="bilinear")
        ax_n.axis("off")
        st.pyplot(fig_n)
    else:
        st.info("Sin suficientes comentarios negativos para generar nube.")

st.divider()

# Fila 3: Extracción de N-gramas (Bigramas y Trigramas)
st.subheader("🗣️ Frases Más Repetidas (Bigramas y Trigramas)")
ng1, ng2 = st.columns(2)
with ng1:
    st.markdown("**Top 10 Bigramas (pares de palabras)**")
    st.dataframe(obtener_ngrams(df_filtrado['text_clean'], n=2, top_k=10), use_container_width=True, hide_index=True)
with ng2:
    st.markdown("**Top 10 Trigramas (frases de 3 palabras)**")
    st.dataframe(obtener_ngrams(df_filtrado['text_clean'], n=3, top_k=10), use_container_width=True, hide_index=True)

st.divider()

# Tabla de resultados ordenada por Impacto Emocional + Botón de descarga
st.subheader("📋 Comentarios Clasificados (Ordenados por Impacto Emocional)")
df_mostrar = df_filtrado.sort_values(by='impacto_emocional', ascending=False)
st.dataframe(
    df_mostrar[['author', 'text_clean', 'sentimiento_label', 'emocion', 'confianza', 'likes', 'impacto_emocional']],
    use_container_width=True
)

csv_bytes = df_mostrar.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
st.download_button(
    label="⬇️ Descargar resultados filtrados en CSV",
    data=csv_bytes,
    file_name="sentimientos_youtube_filtrados.csv",
    mime="text/csv"
)

# Simulador en vivo
st.divider()
st.subheader("🧪 Prueba el Modelo en Tiempo Real")
texto_prueba = st.text_input("Escribe un comentario de prueba para evaluar sentimiento y emoción:")
if texto_prueba:
    s_mod, e_mod = cargar_modelos()
    limpio = limpiar_texto(texto_prueba)
    res_s = s_mod.predict(limpio)
    res_e = e_mod.predict(limpio)
    mapa_s = {'POS': 'Positivo 🙂', 'NEU': 'Neutral 😑', 'NEG': 'Negativo 😠'}
    mapa_e = {'joy': 'Alegría', 'sadness': 'Tristeza', 'anger': 'Enojo', 'surprise': 'Sorpresa', 'disgust': 'Disgusto', 'fear': 'Miedo', 'others': 'Neutral'}
    st.info(
        f"**Sentimiento:** {mapa_s[res_s.output]} | **Emoción:** {mapa_e.get(res_e.output, res_e.output)} | "
        f"**Probabilidades:** POS `{res_s.probas['POS']:.2%}`, NEU `{res_s.probas['NEU']:.2%}`, NEG `{res_s.probas['NEG']:.2%}`"
    )
