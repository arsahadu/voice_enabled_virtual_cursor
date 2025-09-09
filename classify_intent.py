from transformers import pipeline

classifier = pipeline("text-classification", model="intent_model", tokenizer="intent_model")

def predict_intent(text):
    result = classifier(text, top_k=1)[0]
    intent = result["label"]
    confidence = result["score"]
    print(f"🔎 Intent: {intent} (conf: {confidence:.2f})")
    return intent

if __name__ == "__main__":
    print(predict_intent("open chrome"))
    print(predict_intent("க்ரோம் திற"))
    print(predict_intent("scroll down"))
