# lab4_gru.py

import torch
import torch.nn as nn
import torch.optim as optim
import os
import csv
import random

from lab4_rnn import load_data_from_tsv, SimpleTokenizer, pad_sequences, collate_batch
# ==========================================
# Task 3 [Bonus]: Extreme GRU Challenge
# ==========================================

class CustomGRUCell(nn.Module):
    """
    Implement a single GRU step from scratch.
    Reference the gate equations in the slides.
    """
    def __init__(self, input_size, hidden_size):
        super(CustomGRUCell, self).__init__()
        ### TODO: Define your parameters (wr, wz, wn, etc.)
        # Reset Gate, Update Gate
        self.wr = nn.Linear(input_size + hidden_size, hidden_size)
        self.wz = nn.Linear(input_size + hidden_size, hidden_size)
        self.wn = nn.Linear(input_size + hidden_size, hidden_size)


    def forward(self, x, h_prev):
        """
        x: (batch, input_size)
        h_prev: (batch, hidden_size)
        """
        ### TODO: Implement the GRU forward logic
        # return h_t
        input = torch.cat([x, h_prev], dim=1)
        r = torch.sigmoid(self.wr(input)) # Reset gate (batch, hidden_size)
        z = torch.sigmoid(self.wz(input)) # Update gate (batch, hidden_size)
        reset = r * h_prev
        candidate = torch.tanh(self.wn(torch.cat([x, reset], dim=1))) # Candidate hidden state (batch, hidden_size)
        h_t = (1 - z) * candidate + z * h_prev
        return h_t

class SentimentGRU(nn.Module):
    """
    A many-to-one Sentiment Classifier using your CustomGRUCell.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(SentimentGRU, self).__init__()
        ### TODO: Initialize embedding, gru_cell, and fc layers
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru_cell = CustomGRUCell(embed_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)
        ### END TODO

    def forward(self, x):
        """
        x shape: (Batch_Size, Seq_Len)
        """
        ### TODO: Implement the sequence loop and return the final classification logits
        batch_size, seq_len = x.size()
        h_t = torch.zeros(batch_size, self.gru_cell.wr.out_features).to(x.device)

        for t in range(seq_len):
            if t == 0:
                continue
            x_t = self.embedding(x[:, t])
            h_t = self.gru_cell(x_t, h_t)
        logits = self.fc(h_t)
        return logits
        ### END TODO


# ==========================================
# Challenge: Short vs. Long Sequence Analysis
# ==========================================

def subgroup_analysis_test():
    """
    [YOUR TASK]
    1. Load the SST-2 dataset (train.tsv).
    2. Train your Custom GRU on the mixed dataset.
    3. Evaluate its accuracy on two subgroups of the test set:
       - LONG sequences (tokens > 35)
       - SHORT sequences (tokens <= 15)
    
    Observe how the GRU handles different sequence lengths. 
    Does it maintain high accuracy even on the longer reviews?
    """
    print("🚀 Challenge: Implement the subgroup analysis test here!")

    tsv_path = "train.tsv"
    full_data = load_data_from_tsv(tsv_path, limit=30000)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    random.seed(42)
    random.shuffle(full_data)

    train_data = full_data[: int(len(full_data) * 0.9)]
    test_data = full_data[int(len(full_data) * 0.9) :]

    tokenizer = SimpleTokenizer(train_data)

    EMBED_DIM = 128
    HIDDEN_DIM = 256

    model = SentimentGRU(len(tokenizer.word2idx), EMBED_DIM, HIDDEN_DIM, 2)
    model.to(device)
    print("\n模型结构:", model)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("\n=== 开始训练 (SST-2 Dataset) ===")
  
    BATCH_SIZE = 32
    EPOCHS = 10
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        correct = 0
        total = 0
        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i : i + BATCH_SIZE]
            inputs, labels = collate_batch(batch, tokenizer)
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        print(
            f"Epoch {epoch + 1} | Loss: {total_loss / (len(train_data) // BATCH_SIZE + 1):.4f} | Accuracy: {100 * correct / total:.2f}%"
        )



    print("\n=== 测试模型 ===")
    
    short_test = [(text, label) for text, label in test_data if len(text.split()) <= 15]
    long_test = [(text, label) for text, label in test_data if len(text.split()) > 35]
    model.eval()

    with torch.no_grad():
        print("\n=== 短序列测试 ===")
        correct = 0
        total = 0
        for i in range(0, len(short_test), BATCH_SIZE):
            batch = short_test[i : i + BATCH_SIZE]
            inputs, labels = collate_batch(batch, tokenizer)
            inputs, labels = inputs.to(device), labels.to(device)

            logits = model(inputs)
            _, pred = torch.max(logits.data, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
        print(f"短序列准确率: {100 * correct / total:.2f}%")

        print("\n=== 长序列测试 ===")
        correct = 0
        total = 0
        for i in range(0, len(long_test), BATCH_SIZE):
            batch = long_test[i : i + BATCH_SIZE]
            inputs, labels = collate_batch(batch, tokenizer)
            inputs, labels = inputs.to(device), labels.to(device)

            logits = model(inputs)
            _, pred = torch.max(logits.data, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
        print(f"长序列准确率: {100 * correct / total:.2f}%")


if __name__ == "__main__":
    subgroup_analysis_test()
