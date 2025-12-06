# jp_ganbert_pseudo_with_pl_export.py
# GAN-BERT + pseudo-labeling (threshold CE loss) — Japanese BERT対応版
# 追加: バッチ処理全体で閾値を超えた疑似ラベルを CSV 出力

import argparse
import math
import random
import os
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import numpy as np


# -------------------------
# ハイパーパラメータ
# -------------------------
LAMBDA_UNSUP = 1.0
LAMBDA_FAKE = 1.0

PSEUDO_THRESHOLD = 0.7  # ← この確信度を超えると pseudo-label 付与
LAMBDA_PSEUDO = 1.0     # ← 疑似ラベル損失の重み


# -------------------------
# Dataset
# -------------------------
class TextDataset(Dataset):
    def __init__(self, texts, labels=None):
        self.texts = texts
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        out = {"text": str(self.texts[idx])}
        if self.labels is not None:
            out["label"] = int(self.labels[idx])
        return out


# -------------------------
# Models
# -------------------------
class Discriminator(nn.Module):
    def __init__(self, bert_model: AutoModel, num_labels: int, hidden_size: int=768, dropout:float=0.1):
        super().__init__()
        self.bert = bert_model
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels + 1)
        )
    def forward(self, input_ids=None, attention_mask=None, features=None):
        if features is None:
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            pooled = outputs.last_hidden_state[:,0]
        else:
            pooled = features
        logits = self.mlp(pooled)
        return logits, pooled


class Generator(nn.Module):
    def __init__(self, latent_dim:int=100, hidden_size:int=768, dropout:float=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_size),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )
    def forward(self, z):
        return self.net(z)


# -------------------------
# Loss helpers
# -------------------------
def supervised_loss_fn(logits, labels, num_labels):
    logits_real = logits[:, :num_labels]
    return nn.CrossEntropyLoss()(logits_real, labels)

def unsup_real_loss_fn(logits, num_labels):
    probs = torch.softmax(logits, dim=1)
    p_fake = probs[:, num_labels]
    return -torch.mean(torch.log(1.0 - p_fake + 1e-12))

def unsup_fake_loss_fn(logits, num_labels):
    probs = torch.softmax(logits, dim=1)
    p_fake = probs[:, num_labels]
    return -torch.mean(torch.log(p_fake + 1e-12))

def generator_unsup_loss_fn(logits, num_labels):
    probs = torch.softmax(logits, dim=1)
    p_fake = probs[:, num_labels]
    return -torch.mean(torch.log(1.0 - p_fake + 1e-12))

def feature_matching_loss(real_feats, fake_feats):
    return torch.mean((real_feats.mean(dim=0) - fake_feats.mean(dim=0))**2)


# -------------------------
# Data loader helpers
# -------------------------
def load_full_tsv(path):
    df = pd.read_csv(path, sep='\t', header=None, quoting=3, engine='python', encoding='utf-8')
    df.columns = ['full']
    df[['fine_label', 'utterance']] = df['full'].str.split(n=1, pat=' ', expand=True)
    return df[['fine_label','utterance']]


# -------------------------
# Evaluation
# -------------------------
def evaluate(D, tokenizer, test_loader, device, num_labels):
    D.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            texts = batch['text']
            labels = torch.tensor(batch['label'], dtype=torch.long)
            mask = (labels != -1)
            if mask.sum().item() == 0:
                continue
            labels_use = labels[mask].to(device)
            txts_use = [t for i, t in enumerate(texts) if mask[i]]
            enc = tokenizer(txts_use, padding=True, truncation=True, return_tensors='pt').to(device)
            logits, _ = D(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'])
            preds = torch.argmax(logits[:, :num_labels], dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels_use.cpu().tolist())
    if len(all_labels) == 0:
        return 0.0
    return accuracy_score(all_labels, all_preds)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labeled', default='rakuten_data/label.tsv')
    parser.add_argument('--unlabeled', default='rakuten_data/unlabel.tsv')
    parser.add_argument('--test', default='rakuten_data/test.tsv')
    parser.add_argument('--pretrained', default='cl-tohoku/bert-base-japanese')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--latent_dim', type=int, default=100)
    parser.add_argument('--lr_bert', type=float, default=2e-5)
    parser.add_argument('--lr_head', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--pseudo_output', default='pseudo_labels.csv', help='疑似ラベル出力ファイル')
    args = parser.parse_args()

    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # load data
    train_df = load_full_tsv(args.labeled)
    unlabeled_df = pd.read_csv(args.unlabeled, sep='\t', header=None, quoting=3, engine='python', encoding='utf-8')
    unlabeled_df.columns = ['utterance']
    test_df = load_full_tsv(args.test)

    LABEL_SET = ["p","k","y","e","Z","o"]
    label_map = {lab:i for i,lab in enumerate(LABEL_SET)}
    def conv_label(f):
        if pd.isna(f):
            return -1
        base = f.split(':')[0]
        return label_map.get(base, -1)

    train_labels = [conv_label(x) for x in train_df['fine_label'].tolist()]
    test_labels  = [conv_label(x) for x in test_df['fine_label'].tolist()]

    num_L = len(train_df)
    num_U = len(unlabeled_df)
    replicate_factor = max(1, int(math.log(max(1, num_U/ max(1, num_L)))+1))
    print(f"Train: {num_L}, Unlabeled: {num_U}, Test: {len(test_df)}, replicate_factor={replicate_factor}")

    train_texts_rep = (train_df['utterance'].tolist()) * replicate_factor
    train_labels_rep = (train_labels) * replicate_factor

    train_dataset = TextDataset(train_texts_rep, train_labels_rep)
    unlabeled_dataset = TextDataset(unlabeled_df['utterance'].tolist())
    test_dataset = TextDataset(test_df['utterance'].tolist(), test_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # tokenizer / model
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
    bert_model = AutoModel.from_pretrained(args.pretrained)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    D = Discriminator(bert_model, num_labels=len(LABEL_SET)).to(DEVICE)
    G = Generator(latent_dim=args.latent_dim, hidden_size=bert_model.config.hidden_size).to(DEVICE)

    bert_params = list(D.bert.parameters())
    head_params = [p for n,p in D.named_parameters() if 'bert' not in n]
    optimizer_D = optim.AdamW([{'params': bert_params, 'lr': args.lr_bert}, {'params': head_params, 'lr': args.lr_head}])
    optimizer_G = optim.AdamW(G.parameters(), lr=args.lr_head)

    unl_iter = iter(unlabeled_loader)
    num_labels = len(LABEL_SET)

    # 疑似ラベル収集用リスト
    all_pseudo_texts = []
    all_pseudo_labels = []
    all_pseudo_conf = []

    for epoch in range(1, args.epochs+1):
        D.train(); G.train()
        total_D_loss = 0.0
        total_G_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for sup_batch in pbar:
            texts_sup = sup_batch['text']
            labels_sup = torch.tensor(sup_batch['label'], dtype=torch.long).to(DEVICE)
            mask = (labels_sup != -1)
            if mask.sum().item() == 0:
                continue
            labels_use = labels_sup[mask]
            txts_use = [t for i,t in enumerate(texts_sup) if mask[i]]

            enc = tokenizer(txts_use, padding=True, truncation=True, return_tensors='pt').to(DEVICE)
            logits_sup, feats_sup = D(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'])
            L_sup = supervised_loss_fn(logits_sup, labels_use, num_labels)

            # Unlabeled batch
            try:
                unlab_batch = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unlabeled_loader)
                unlab_batch = next(unl_iter)

            texts_unlab = unlab_batch['text']
            enc_un = tokenizer(texts_unlab, padding=True, truncation=True, return_tensors='pt').to(DEVICE)
            logits_unlab, feats_unlab = D(input_ids=enc_un['input_ids'], attention_mask=enc_un['attention_mask'])

            # GAN-BERT original unsupervised losses
            L_unsup = unsup_real_loss_fn(logits_unlab, num_labels)

            # Fake part for D
            z = torch.randn(len(texts_unlab), args.latent_dim, device=DEVICE)
            fake_feats_for_D = G(z)
            logits_fake_detach, _ = D(features=fake_feats_for_D.detach())
            L_fake = unsup_fake_loss_fn(logits_fake_detach, num_labels)

            # Feature Matching
            feat_match = feature_matching_loss(feats_sup, fake_feats_for_D)

            # ★ Pseudo-Label 部分
            logits_for_pl = logits_unlab[:, :num_labels]
            probs = torch.softmax(logits_for_pl, dim=1)
            conf, pseudo_labels = torch.max(probs, dim=1)
            pl_mask = (conf > PSEUDO_THRESHOLD)

            if pl_mask.sum() > 0:
                # Pseudo-Label 用損失
                L_pseudo = nn.CrossEntropyLoss()(logits_for_pl[pl_mask], pseudo_labels[pl_mask])

                # バッチの疑似ラベル収集
                for i, use in enumerate(pl_mask):
                    if use:
                        all_pseudo_texts.append(texts_unlab[i])
                        all_pseudo_labels.append(pseudo_labels[i].item())
                        all_pseudo_conf.append(conf[i].item())
            else:
                L_pseudo = torch.tensor(0.0, device=DEVICE)

            # D 最終 loss
            loss_D = L_sup + LAMBDA_UNSUP*L_unsup + LAMBDA_FAKE*L_fake + feat_match + LAMBDA_PSEUDO*L_pseudo

            optimizer_D.zero_grad()
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            optimizer_D.step()
            total_D_loss += loss_D.item()

            # G の更新
            z2 = torch.randn(len(texts_unlab), args.latent_dim, device=DEVICE)
            fake_feats = G(z2)
            logits_fake_for_G, _ = D(features=fake_feats)
            L_G_unsup = generator_unsup_loss_fn(logits_fake_for_G, num_labels)
            with torch.no_grad():
                real_feat_for_fm = feats_unlab.detach()
            L_fm = feature_matching_loss(real_feat_for_fm, fake_feats)
            loss_G = L_G_unsup + L_fm
            optimizer_G.zero_grad()
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            optimizer_G.step()
            total_G_loss += loss_G.item()

            pbar.set_postfix({
                "D_loss": total_D_loss/(pbar.n+1),
                "G_loss": total_G_loss/(pbar.n+1),
                "Pseudo": L_pseudo.item()
            })

        print(f"Epoch {epoch} — D_loss: {total_D_loss/len(train_loader):.4f}, G_loss: {total_G_loss/len(train_loader):.4f}")
        acc = evaluate(D, tokenizer, test_loader, DEVICE, num_labels)
        print(f"  Eval acc: {acc:.4f}")

    # すべての疑似ラベルを CSV 出力
    pseudo_df = pd.DataFrame({
        "text": all_pseudo_texts,
        "pseudo_label": all_pseudo_labels,
        "confidence": all_pseudo_conf
    })
    pseudo_df.to_csv(args.pseudo_output, index=False, encoding='utf-8')
    print(f"\nAll pseudo-labels saved to: {args.pseudo_output}")

    print("Training finished.")


if __name__ == '__main__':
    main()
