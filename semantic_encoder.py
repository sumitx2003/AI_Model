from transformers import pipeline

# Pretrained on large emotion datasets (GoEmotions-like)
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=1
)

def semantic_encode(text):
    result = emotion_classifier(text)[0][0]

    emotion = result["label"]
    confidence = round(result["score"], 3)

    text_l = text.lower()

    if "?" in text:
        intent = "question"
    elif any(w in text_l for w in ["hello", "hi", "hey"]):
        intent = "greeting"
    elif any(w in text_l for w in ["thanks", "thank you"]):
        intent = "gratitude"
    elif any(w in text_l for w in ["sorry"]):
        intent = "apology"
    elif any(w in text_l for w in ["bye", "goodbye"]):
        intent = "farewell"
    else:
        intent = "statement"

    return {
        "emotion": emotion,
        "intent": intent,
        "confidence": confidence
    }
