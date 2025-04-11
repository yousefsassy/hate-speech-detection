from transformers import pipeline

classifier = pipeline("text-classification", model="models/saved_model/checkpoint-final", tokenizer="models/saved_model/tokenizer")

if __name__ == "__main__":
    text = input("💬 Enter text: ")
    result = classifier(text)[0]
    print(f"🔥 Label: {result['label']} | 💯 Score: {result['score']:.4f}")