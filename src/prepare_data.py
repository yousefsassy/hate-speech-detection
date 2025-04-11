from transformers import DebertaForSequenceClassification, Trainer, TrainingArguments, DebertaTokenizer
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score

# Load tokenized dataset
dataset = load_from_disk("data/tokenized/hatemoji_build")
train_dataset = dataset["train"]
eval_dataset = dataset["validation"] if "validation" in dataset else train_dataset.train_test_split(test_size=0.1)["test"]

# Load model
model = DebertaForSequenceClassification.from_pretrained("microsoft/deberta-base", num_labels=2)

# Define metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds)
    }

# Training config
training_args = TrainingArguments(
    output_dir="models/saved_model",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    evaluation_strategy="epoch",
    logging_dir="./logs",
    learning_rate=5e-5,
    save_strategy="epoch",
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    print("🚀 Starting training...")
    trainer.train()
    trainer.save_model("models/saved_model/checkpoint-final")
    tokenizer = DebertaTokenizer.from_pretrained("microsoft/deberta-base")
    tokenizer.save_pretrained("models/saved_model/tokenizer")
    print("✅ Training complete.")
