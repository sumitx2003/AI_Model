SEMANTIC_RESPONSE_MAP = {
    "joy": [
        "I am happy to communicate.",
        "This interaction feels positive."
    ],
    "anger": [
        "I am feeling frustrated.",
        "There seems to be tension."
    ],
    "sadness": [
        "I am feeling a bit low."
    ],
    "fear": [
        "I feel uncertain."
    ],
    "surprise": [
        "That was unexpected."
    ],
    "gratitude": [
        "I appreciate that."
    ],
    "neutral": [
        "I am listening.",
        "Please continue."
    ]
}

def semantic_decode(semantic):
    emotion = semantic["emotion"]
    responses = SEMANTIC_RESPONSE_MAP.get(emotion, SEMANTIC_RESPONSE_MAP["neutral"])
    return responses[hash(emotion) % len(responses)]
