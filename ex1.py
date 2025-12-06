import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch import nn, optim
from tqdm import tqdm
import numpy as np

# --- 設定 ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
pretrained_model = "bert-base-uncased"
batch_size = 16
epochs = 20
lr = 2e-5

# --- データ読み込み ---
# 修正版 load_data
def load_data(path):
    df = pd.read_csv(path, sep='\t', header=None)
    df.columns = ['full']
    # str.split: 最大1回分割、expand=Trueをキーワード引数で渡す
    df[['fine_label', 'utterance']] = df['full'].str.split(' ', n=1, expand=True)
    return df[['fine_label', 'utterance']]


train_df = load_data("data/labeled.tsv")
unlabeled_df = pd.read_csv("data/unlabeled.tsv", sep='\t', header=None)
unlabeled_df.columns = ['utterance']
test_df = load_data("data/test.tsv")

print(f"Train samples: {len(train_df)}, Unlabeled samples: {len(unlabeled_df)}, Test samples: {len(test_df)}")

# --- ラベルマッピング ---
label_set = ["NUM","HUM","ENTY","DESC","LOC","ABBR"]
label_map = {k:i for i,k in enumerate(label_set)}

def convert_label(l):
    # ラベルが未知なら -1
    base_label = l.split(':')[0]
    return label_map.get(base_label, -1)

train_labels = [convert_label(l) for l in train_df['fine_label']]
test_labels = [convert_label(l) for l in test_df['fine_label']]

# --- データセット ---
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

train_dataset = TextDataset(train_df['utterance'].tolist(), train_labels)
unlabeled_dataset = TextDataset(unlabeled_df['utterance'].tolist())
test_dataset = TextDataset(test_df['utterance'].tolist(), test_labels)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# --- モデル ---
tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
model = AutoModelForSequenceClassification.from_pretrained(
    pretrained_model, num_labels=len(label_set)
).to(device)

optimizer = optim.AdamW(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()

# --- 訓練 ---
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [Supervised]"):
        texts = batch['text']
        labels = torch.tensor(batch['label']).to(device)
        # ラベルが -1 のサンプルは無視
        mask = labels != -1
        if mask.sum() == 0:
            continue
        labels = labels[mask]
        enc = tokenizer([t for i,t in enumerate(texts) if mask[i]], padding=True, truncation=True, return_tensors='pt').to(device)
        outputs = model(**enc)
        loss = criterion(outputs.logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")

    # --- 半教師あり学習部分（簡易版） ---
    model.eval()
    for batch in tqdm(unlabeled_loader, desc=f"Epoch {epoch+1} [Unlabeled]"):
        texts = batch['text']
        enc = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = model(**enc)
        # 疑似ラベルを取得
        pseudo_labels = torch.argmax(outputs.logits, dim=1)
        pseudo_labels = pseudo_labels.detach()  # 勾配不要
        # 小さいバッチで勾配を通して更新
        model.train()
        enc = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(device)
        outputs = model(**enc)
        loss = criterion(outputs.logits, pseudo_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()

# --- 評価 ---
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for batch in test_loader:
        texts = batch['text']
        labels = torch.tensor(batch['label']).to(device)
        mask = labels != -1
        if mask.sum() == 0:
            continue
        labels = labels[mask]
        enc = tokenizer([t for i,t in enumerate(texts) if mask[i]], padding=True, truncation=True, return_tensors='pt').to(device)
        outputs = model(**enc)
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

from sklearn.metrics import accuracy_score
acc = accuracy_score(all_labels, all_preds)
print("Test Accuracy:", acc)
