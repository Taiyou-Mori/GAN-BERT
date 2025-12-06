# train_experiment.py
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch import nn, optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score

# ==============================
# データ読み込み
# ==============================
train_df = pd.read_csv("data/labeled.tsv", sep="\t")
test_df  = pd.read_csv("data/test.tsv", sep="\t")

# 列分割: 'fine_label utterance' -> 'fine_label', 'utterance'
for df in [train_df, test_df]:
    df[['fine_label','utterance']] = df[df.columns[0]].str.split(' ', n=1, expand=True)

# ラベルマップ
label_list = ["NUM","HUM","ENTY","DESC","LOC","ABBR"]
label_map  = {label: idx for idx, label in enumerate(label_list)}

def convert_label(fine_label):
    main_label = fine_label.split(":")[0]
    return label_map.get(main_label, 0)  # 未知ラベルは0

train_labels = train_df['fine_label'].apply(convert_label).tolist()
test_labels  = test_df['fine_label'].apply(convert_label).tolist()
train_texts  = train_df['utterance'].tolist()
test_texts   = test_df['utterance'].tolist()

print(f"Train samples: {len(train_texts)}, Test samples: {len(test_texts)}")

# ==============================
# Dataset
# ==============================
class TextDataset(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item

train_dataset = TextDataset(train_texts, train_labels)
test_dataset  = TextDataset(test_texts, test_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

# ==============================
# モデル & トークナイザー
# ==============================
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=len(label_list)
).cuda()

# ==============================
# 学習設定
# ==============================
optimizer = optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

# ==============================
# 学習ループ
# ==============================
model.train()
for epoch in range(3):
    epoch_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        texts  = batch['text']
        labels = torch.tensor(batch['label']).to('cuda')

        enc = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to('cuda')
        outputs = model(**enc)
        loss = criterion(outputs.logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1} Loss: {epoch_loss/len(train_loader):.4f}")

# ==============================
# 評価
# ==============================
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Evaluating"):
        texts  = batch['text']
        labels = torch.tensor(batch['label']).to('cuda')

        enc = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to('cuda')
        outputs = model(**enc)
        preds = torch.argmax(outputs.logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
print(f"Test Accuracy: {acc:.4f}")
