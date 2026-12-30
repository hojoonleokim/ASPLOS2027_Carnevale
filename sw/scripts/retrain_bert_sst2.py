"""Fine-tune BERT-Base on SST-2 (3 epochs) and store the model in models/."""

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from transformers import get_linear_schedule_with_warmup

NAME = "google-bert/bert-base-uncased"
EPOCHS, BATCH = 3, 32
HELD_OUT = 8192  # first training sentences, left out as for the model of the paper


def main(folder):
    torch.manual_seed(123)
    tokenizer = AutoTokenizer.from_pretrained(NAME)
    net = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).cuda()
    tokenize = lambda x: tokenizer(x["sentence"], max_length=128, truncation=True)
    data = load_dataset("nyu-mll/glue", "sst2").map(tokenize, batched=True, remove_columns=["sentence", "idx"])
    collate = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train = data["train"].select(range(HELD_OUT, len(data["train"])))
    train = torch.utils.data.DataLoader(train, BATCH, shuffle=True, collate_fn=collate)
    test = torch.utils.data.DataLoader(data["validation"], BATCH, collate_fn=collate)
    adam = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0)
    schedule = get_linear_schedule_with_warmup(adam, 0, EPOCHS * len(train))
    for epoch in range(EPOCHS):
        net.train()
        for batch in train:
            loss = net(**batch.to("cuda")).loss
            loss.backward()
            adam.step()
            schedule.step()
            adam.zero_grad()
        net.eval()
        with torch.no_grad():
            correct = sum((net(**b.to("cuda")).logits.argmax(-1) == b["labels"]).sum().item() for b in test)
        accuracy = correct / len(data["validation"])
        print(f"epoch {epoch + 1}: loss {loss.item():.4f}, validation accuracy {accuracy:.4f}", flush=True)
    net.save_pretrained(folder)
    tokenizer.save_pretrained(folder)


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1] / "models/bert_base_sst2")
