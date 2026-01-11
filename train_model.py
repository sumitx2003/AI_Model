from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
import json
import torch

MODEL = "google/flan-t5-small"

tokenizer = T5Tokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL)

with open("dataset.json") as f:
    data = json.load(f)

inputs = [d["input"] for d in data]
outputs = [d["output"] for d in data]

enc_inputs = tokenizer(inputs, padding=True, truncation=True, return_tensors="pt")
enc_outputs = tokenizer(outputs, padding=True, truncation=True, return_tensors="pt")

class ChatDataset(torch.utils.data.Dataset):
    def __len__(self): return len(inputs)
    def __getitem__(self, idx):
        return {
            "input_ids": enc_inputs["input_ids"][idx],
            "attention_mask": enc_inputs["attention_mask"][idx],
            "labels": enc_outputs["input_ids"][idx]
        }

args = TrainingArguments(
    output_dir="my_model",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    learning_rate=3e-4,
    logging_steps=5,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ChatDataset()
)

trainer.train()
model.save_pretrained("my_model")
tokenizer.save_pretrained("my_model")
