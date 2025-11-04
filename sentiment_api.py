from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from nltk.sentiment import SentimentIntensityAnalyzer
from loguru import logger
import nltk
import os
from datetime import datetime

# 🔹 Télécharger le lexique VADER si nécessaire
nltk.download('vader_lexicon')

# 🔹 Créer le dossier logs s'il n'existe pas
os.makedirs("logs", exist_ok=True)

# 🔹 Configurer loguru
log_file = "logs/sentiment_api.log"
logger.add(log_file, rotation="1 week", level="INFO", encoding="utf-8")

# 🔹 Créer l'application FastAPI
app = FastAPI(
    title="API d'analyse de sentiment",
    description="API utilisant VADER (NLTK) avec validation et journalisation via Loguru.",
    version="1.2"
)

# 🔹 Modèle Pydantic pour la validation
class Texte(BaseModel):
    text: str = Field(
        ...,
        title="Texte à analyser",
        description="Le texte dont on veut analyser le sentiment",
        min_length=2,
        max_length=1000,
        example="I love learning Python!"
    )

# 🔹 Initialiser l'analyseur de sentiments
sia = SentimentIntensityAnalyzer()

# 🔹 Endpoint principal
@app.post("/analyse_sentiment/")
async def analyse_sentiment(data: Texte, request: Request):
    try:
        # Journaliser la requête reçue
        client_host = request.client.host
        logger.info(f"Requête reçue de {client_host}: {data.text}")

        if not data.text.strip():
            logger.warning("Texte vide reçu.")
            raise HTTPException(status_code=400, detail="Le texte ne peut pas être vide.")

        # Analyse du sentiment
        result = sia.polarity_scores(data.text)
        logger.info(f"Résultat pour '{data.text}': {result}")

        return {"texte": data.text, "sentiment": result}

    except Exception as e:
        # Journaliser toute erreur inattendue
        logger.exception(f"Erreur lors de l'analyse : {str(e)}")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur.")
