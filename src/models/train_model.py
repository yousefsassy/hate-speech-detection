from transformers import DebertaForSequenceClassification, Trainer, TrainingArguments, DebertaTokenizer
from datasets import load_from_disk

# Load tokenized HatemojiBuild
dataset = load_from_disk("data/tokenized/hatemoji_build")

# Split manually if needed
train_dataset = dataset["train"]
val_dataset = dataset["validation"] if "validation" in dataset else train_dataset.train_test_split(test_size=0.1)["test"]

# Load model
model = DebertaForSequenceClassification.from_pretrained("microsoft/deberta-base", num_labels=2)

# Training args
training_args = TrainingArguments(
    output_dir="./models/saved_model",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    evaluation_strategy="epoch",
    logging_dir="./logs",
    learning_rate=5e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

if __name__ == "__main__":
    print("🚀 Training started...")
    trainer.train()
    print("✅ Training complete.")
    trainer.save_model("./models/saved_model")
    tokenizer = DebertaTokenizer.from_pretrained("microsoft/deberta-base")
    tokenizer.save_pretrained("./models/saved_model/tokenizer")
