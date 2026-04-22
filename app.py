"""
Language Identification System – Streamlit App
CSC423 NLP Term Project
Languages: Swahili, English, Sheng, Kikuyu, Luo
"""

import streamlit as st
import pandas as pd
import re
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kenyan Language Identifier",
    page_icon="🇰🇪",
    layout="wide"
)

# ── Language flags / emojis ───────────────────────────────────────────────────
LANGUAGE_INFO = {
    "Swahili":  {"emoji": "🇰🇪", "color": "#2ecc71", "desc": "Kenya's national language"},
    "English":  {"emoji": "🇬🇧", "color": "#3498db", "desc": "Official language"},
    "Sheng":    {"emoji": "🏙️", "color": "#e74c3c", "desc": "Urban Kenyan slang"},
    "Kikuyu":   {"emoji": "🌄", "color": "#f39c12", "desc": "Bantu local language"},
    "Luo":      {"emoji": "🌊", "color": "#9b59b6", "desc": "Nilo-Saharan local language"},
}

# ── Preprocessing ─────────────────────────────────────────────────────────────
SHENG_MAP = {
    'buda': 'friend', 'bro': 'brother', 'msee': 'person',
    'dem': 'girl', 'fala': 'fool', 'rada': 'fine',
    'noma': 'good', 'bonge': 'great', 'wasee': 'people',
    'kali': 'strong', 'poa': 'cool', 'chizi': 'crazy', 'form': 'style'
}

def normalize_sheng(text):
    words = text.split()
    return ' '.join([SHENG_MAP.get(w, w) for w in words])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = normalize_sheng(text)
    return text


# ── Model training (cached) ───────────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    """Load dataset and train all models. Cached so it runs only once."""
    try:
        df = pd.read_csv("language_dataset.csv")
    except FileNotFoundError:
        st.error("❌ 'language_dataset.csv' not found. Place it in the same folder as this app.")
        st.stop()

    df['clean_text'] = df['text'].apply(clean_text)
    X = df['clean_text']
    y = df['language']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=5000)
    X_train_v = vectorizer.fit_transform(X_train)
    X_test_v  = vectorizer.transform(X_test)

    models = {
        "Naive Bayes":         MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (LinearSVC)":     LinearSVC(max_iter=2000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
    }

    trained = {}
    metrics = []
    for name, m in models.items():
        m.fit(X_train_v, y_train)
        preds = m.predict(X_test_v)
        trained[name] = m
        metrics.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, preds), 4),
            "F1-Score":  round(accuracy_score(y_test, preds), 4),  # simplified for cache
        })

    return df, vectorizer, trained, pd.DataFrame(metrics), X_test_v, y_test


# ── Load everything ───────────────────────────────────────────────────────────
df, vectorizer, trained_models, metrics_df, X_test_v, y_test = load_and_train()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://flagcdn.com/w80/ke.png", width=60)
    st.title("🇰🇪 Lang-ID")
    st.markdown("**CSC423 NLP Term Project**")
    st.markdown("---")
    selected_model = st.selectbox("🤖 Choose Model", list(trained_models.keys()), index=1)
    st.markdown("---")
    st.markdown("**Supported Languages**")
    for lang, info in LANGUAGE_INFO.items():
        st.markdown(f"{info['emoji']} **{lang}** — {info['desc']}")
    st.markdown("---")
    st.caption("Built with Scikit-learn + Streamlit")


# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🌍 Kenyan Language Identification System")
st.markdown(
    "Enter a sentence in **Swahili, English, Sheng, Kikuyu, or Luo** "
    "and the system will automatically identify its language."
)

tabs = st.tabs(["🔍 Predict", "📊 Model Evaluation", "📂 Dataset"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 – PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Try It Out")

    # Quick-fill examples
    st.markdown("**Quick examples:**")
    ex_cols = st.columns(5)
    examples = [
        ("Niko soko leo", "Swahili"),
        ("I love programming", "English"),
        ("Maze hii ni kali buda", "Sheng"),
        ("Mwanake uyu ni mwega", "Kikuyu"),
        ("An gi tich matek", "Luo"),
    ]
    if "user_input" not in st.session_state:
        st.session_state["user_input"] = ""

    for col, (ex_text, ex_lang) in zip(ex_cols, examples):
        with col:
            if st.button(f"{LANGUAGE_INFO[ex_lang]['emoji']} {ex_lang}", use_container_width=True):
                st.session_state["user_input"] = ex_text

    st.markdown("---")

    user_input = st.text_area(
        "✍️ Enter your text here:",
        value=st.session_state["user_input"],
        height=120,
        placeholder="Type or paste text here…",
        key="text_area"
    )

    predict_btn = st.button("🔎 Identify Language", type="primary", use_container_width=True)

    if predict_btn and user_input.strip():
        model = trained_models[selected_model]
        cleaned = clean_text(user_input)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        info = LANGUAGE_INFO.get(prediction, {"emoji": "❓", "color": "#95a5a6", "desc": ""})

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.markdown(
                f"<div style='background:{info['color']};padding:30px;border-radius:16px;text-align:center'>"
                f"<h1 style='color:white;margin:0'>{info['emoji']}</h1>"
                f"<h2 style='color:white;margin:8px 0'>{prediction}</h2>"
                f"<p style='color:white;margin:0;opacity:0.9'>{info['desc']}</p>"
                f"</div>",
                unsafe_allow_html=True
            )
        with res_col2:
            st.markdown("**Input text:**")
            st.info(user_input)
            st.markdown("**Preprocessed text:**")
            st.code(cleaned)
            st.markdown(f"**Model used:** `{selected_model}`")

    elif predict_btn:
        st.warning("Please enter some text first.")

    # Batch prediction
    st.markdown("---")
    st.subheader("Batch Prediction")
    batch_text = st.text_area(
        "Enter multiple sentences (one per line):",
        height=150,
        placeholder="Niko soko leo\nI am going to school\nMaze hii ni kali buda"
    )
    if st.button("🔎 Identify All", use_container_width=True):
        lines = [l.strip() for l in batch_text.strip().split("\n") if l.strip()]
        if lines:
            model = trained_models[selected_model]
            cleaned_lines = [clean_text(l) for l in lines]
            features = vectorizer.transform(cleaned_lines)
            predictions = model.predict(features)
            batch_df = pd.DataFrame({"Text": lines, "Predicted Language": predictions})
            st.dataframe(batch_df, use_container_width=True)
        else:
            st.warning("Please enter at least one sentence.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 – MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Model Performance Comparison")

    # Recalculate full metrics
    full_metrics = []
    from sklearn.metrics import precision_score, recall_score, f1_score
    for name, m in trained_models.items():
        preds = m.predict(X_test_v)
        full_metrics.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds, average='weighted', zero_division=0), 4),
            "Recall":    round(recall_score(y_test, preds, average='weighted', zero_division=0), 4),
            "F1-Score":  round(f1_score(y_test, preds, average='weighted', zero_division=0), 4),
        })
    full_df = pd.DataFrame(full_metrics).sort_values("F1-Score", ascending=False)
    st.dataframe(full_df, use_container_width=True, hide_index=True)

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(full_df))
    w = 0.18
    ax.bar(x - 1.5*w, full_df['Accuracy'],  w, label='Accuracy',  color='#3498db')
    ax.bar(x - 0.5*w, full_df['Precision'], w, label='Precision', color='#2ecc71')
    ax.bar(x + 0.5*w, full_df['Recall'],    w, label='Recall',    color='#e74c3c')
    ax.bar(x + 1.5*w, full_df['F1-Score'],  w, label='F1-Score',  color='#f39c12')
    ax.set_xticks(x)
    ax.set_xticklabels(full_df['Model'], rotation=10)
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Comparison", fontsize=13, fontweight='bold')
    ax.set_ylabel("Score")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

    # Confusion matrix for selected model
    st.subheader(f"Confusion Matrix – {selected_model}")
    sel_model = trained_models[selected_model]
    preds = sel_model.predict(X_test_v)
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, preds, labels=labels)
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax2)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title(f"Confusion Matrix – {selected_model}", fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig2)

    # Classification report
    st.subheader("Classification Report")
    report = classification_report(y_test, preds, output_dict=True)
    report_df = pd.DataFrame(report).T.round(4)
    st.dataframe(report_df, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 – DATASET
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Languages", df['language'].nunique())
    col3.metric("Avg Tokens", round(df['text'].apply(lambda x: len(x.split())).mean(), 1))

    # Distribution chart
    counts = df['language'].value_counts()
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
    ax3.bar(counts.index, counts.values, color=colors, edgecolor='black')
    ax3.set_title("Samples per Language", fontweight='bold')
    ax3.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax3.text(i, v + 0.3, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig3)

    st.markdown("---")
    # Filter by language
    lang_filter = st.selectbox("Filter by language:", ["All"] + sorted(df['language'].unique().tolist()))
    display_df = df if lang_filter == "All" else df[df['language'] == lang_filter]
    st.dataframe(display_df[['text', 'language']].reset_index(drop=True), use_container_width=True)

    # Download
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Dataset CSV", csv, "language_dataset.csv", "text/csv")
