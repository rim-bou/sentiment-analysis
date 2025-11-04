import streamlit as st
import requests
from loguru import logger
from datetime import datetime
import os

# --- Configuration du logger ---
os.makedirs("logs", exist_ok=True)
logger.add("logs/sentiment_streamlit.log", rotation="1 MB", level="INFO")

# --- Configuration de la page ---
st.set_page_config(
    page_title="Analyse de Sentiment",
    page_icon="💬",
    layout="centered"
)

# --- Titre principal ---
st.title("🧠 Analyse de Sentiment (FastAPI + NLTK)")

st.markdown("""
Entrez un texte pour analyser son **sentiment** grâce à l'API FastAPI.  
Le modèle **VADER (NLTK)** calcule les scores suivants :
- 😡 **Négatif**
- 😐 **Neutre**
- 😊 **Positif**
- ⚖️ **Score global (compound)**
""")

# --- Zone de saisie ---
texte = st.text_area("✍️ Entrez un texte à analyser :", height=150)

# --- Bouton d'analyse ---
if st.button("Analyser"):
    if texte.strip() == "":
        st.warning("⚠️ Merci d’entrer un texte avant de lancer l’analyse.")
        logger.warning("Aucune entrée utilisateur (champ vide).")
    else:
        try:
            api_url = "http://127.0.0.1:8000/analyse_sentiment/"
            logger.info(f"Texte soumis à {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} : {texte}")

            # Envoi du texte à l’API
            response = requests.post(api_url, json={"text": texte})

            if response.status_code == 200:
                data = response.json()
                sentiment = data["sentiment"]

                # Log du résultat
                logger.info(f"Résultat API : {sentiment}")

                st.success("✅ Analyse réussie !")
                st.json(sentiment)

                # Affichage détaillé
                st.write(f"**Positif :** {sentiment['pos']}")
                st.write(f"**Neutre :** {sentiment['neu']}")
                st.write(f"**Négatif :** {sentiment['neg']}")
                st.write(f"**Score global (compound) :** {sentiment['compound']}")

            else:
                logger.error(f"Erreur API {response.status_code} : {response.text}")
                st.error(f"❌ Erreur {response.status_code} : {response.text}")

        except requests.exceptions.ConnectionError:
            logger.exception("Échec de connexion à l’API FastAPI.")
            st.error("🚫 Impossible de se connecter à l’API FastAPI. Vérifie qu’elle tourne avec `uvicorn sentiment_api:app --reload`.")
