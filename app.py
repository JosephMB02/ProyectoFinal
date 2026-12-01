import re
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
from pysentimiento import create_analyzer

# Configuración general de la página
st.set_page_config(page_title="Análisis de Sentimientos YouTube", page_icon="📊", layout="wide")

DEFAULT_VIDEO_URL = "https://youtu.be/vQjNyUr0jiI?si=AOImNYEiTFQV5xeR"

# Cargar modelo preentrenado en caché para evitar recargas
@st.cache_resource
def cargar_modelo():
    return create_analyzer(task="sentiment", lang="es")

# Limpiar texto conservando emojis y signos expresivos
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

# Ejecutar pipeline de extracción, limpieza e inferencia en caché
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

    analyzer = cargar_modelo()
    preds = analyzer.predict(df['text_clean'].tolist())
    mapa = {'POS': 'Positivo', 'NEU': 'Neutral', 'NEG': 'Negativo'}

    df['sentimiento'] = [p.output for p in preds]
    df['sentimiento_label'] = df['sentimiento'].map(mapa)
    df['prob_POS'] = [round(p.probas['POS'], 4) for p in preds]
    df['prob_NEU'] = [round(p.probas['NEU'], 4) for p in preds]
    df['prob_NEG'] = [round(p.probas['NEG'], 4) for p in preds]
    df['confianza'] = df[['prob_POS', 'prob_NEU', 'prob_NEG']].max(axis=1)
    return df

# Interfaz principal
st.title("📊 Pipeline de Análisis de Sentimientos en YouTube")
st.markdown("Extracción real de comentarios, limpieza de texto e inferencia con **RoBERTa (`pysentimiento`)**.")

# Barra lateral de controles y escenarios
st.sidebar.header("⚙️ Configuración del Pipeline")
video_url = st.sidebar.text_input("URL del video de YouTube:", value=DEFAULT_VIDEO_URL)
limite = st.sidebar.slider("Máximo de comentarios a extraer:", min_value=50, max_value=1000, value=250, step=50)

# Cargar datos iniciales o desde CSV preprocesado si existe y coincide la URL
with st.spinner("Extrayendo comentarios reales y ejecutando modelo Transformer..."):
    try:
        df = procesar_video(video_url, max_comentarios=limite)
    except Exception as e:
        st.error(f"Error al procesar el video: {e}")
        st.stop()

if df.empty:
    st.warning("No se encontraron comentarios disponibles para este video.")
    st.stop()

# Filtros interactivos de exploración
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

# Visualizaciones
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
    st.subheader("Distribución de Confianza por Clase")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    if not df_filtrado.empty:
        sns.boxplot(data=df_filtrado, x='sentimiento_label', y='confianza', order=orden, palette=colores, ax=ax2)
    ax2.set_xlabel("Sentimiento")
    ax2.set_ylabel("Probabilidad (Confianza)")
    st.pyplot(fig2)


# Nube de palabras de los comentarios filtrados
st.subheader("☁️ Nube de Palabras de los Comentarios")
texto_wc = " ".join(df_filtrado['text_clean'].dropna().tolist())
stopwords_comunes = {
    "de", "la", "que", "el", "en", "y", "a", "los", "un", "una", "con", "no", "es",
    "para", "mi", "se", "del", "al", "lo", "este", "por", "las", "como", "más", "pero",
    "the", "and", "to", "of", "a", "is", "in", "it", "this", "that", "for", "on"
}
if texto_wc.strip():
    wc = WordCloud(
        width=800,
        height=350,
        background_color="white",
        stopwords=stopwords_comunes,
        colormap="viridis",
        min_font_size=10
    ).generate(texto_wc)
    fig_wc, ax_wc = plt.subplots(figsize=(10, 4))
    ax_wc.imshow(wc, interpolation="bilinear")
    ax_wc.axis("off")
    plt.tight_layout(pad=0)
    st.pyplot(fig_wc)

# Tabla de resultados
st.subheader("📋 Comentarios Clasificados")
st.dataframe(
    df_filtrado[['author', 'text_clean', 'sentimiento_label', 'confianza', 'likes', 'time']],
    use_container_width=True
)

# Simulador en vivo para probar frases nuevas
st.divider()
st.subheader("🧪 Prueba el Modelo en Tiempo Real")
texto_prueba = st.text_input("Escribe un comentario de prueba para evaluar el modelo:")
if texto_prueba:
    modelo = cargar_modelo()
    res = modelo.predict(limpiar_texto(texto_prueba))
    mapa = {'POS': 'Positivo 🙂', 'NEU': 'Neutral 😑', 'NEG': 'Negativo 😠'}
    st.info(f"**Predicción:** {mapa[res.output]} | **Probabilidades:** POS: `{res.probas['POS']:.2%}`, NEU: `{res.probas['NEU']:.2%}`, NEG: `{res.probas['NEG']:.2%}`")
