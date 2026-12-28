from transformers import pipeline

# Emotion model (28 GoEmotions categories) loaded locally to avoid paid HF router calls
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

emotion_classifier = pipeline(
    task="text-classification",
    model=EMOTION_MODEL,
    tokenizer=EMOTION_MODEL,
    truncation=True,
)

# Stress / mental-health classifier loaded locally
# Pick one of these models:
#   - "ourafla/mental-health-bert-finetuned"
#   - "dsuram/distilbert-mentalhealth-classifier"
STRESS_MODEL = "ourafla/mental-health-bert-finetuned"

stress_classifier = pipeline(
    task="text-classification",
    model=STRESS_MODEL,
    tokenizer=STRESS_MODEL,
    truncation=True,
)


def detect_emotion(text: str) -> dict:
    """Evaluates text against GoEmotions categories."""
    try:
        results = emotion_classifier(text)
        top = results[0]
        return {"emotion": top["label"], "emotion_score": float(top["score"])}
    except Exception as e:
        print(f"  [EMOTION ERROR] {type(e).__name__}: {e}")
        return {"emotion": "neutral", "emotion_score": 0.0}


STRESS_LABELS = {
    "LABEL_0": "Anxiety",
    "LABEL_1": "Depression",
    "LABEL_2": "Normal",
    "LABEL_3": "Suicidal",
}


def detect_stress(text: str) -> dict:
    """Evaluates text for mental distress indicators using a fine-tuned classifier."""
    try:
        results = stress_classifier(text)
        top = results[0]
        raw_label = top["label"]
        label = STRESS_LABELS.get(raw_label, raw_label)
        return {"stress_level": label, "stress_score": float(top["score"])}
    except Exception as e:
        print(f"  [STRESS ERROR] {type(e).__name__}: {e}")
        return {"stress_level": "unknown", "stress_score": 0.0}
