import torch
import torch.nn as nn
import torch.optim as optim

# Load dataset
with open("dataset.txt", "r") as f:
    text = f.read()

chars = sorted(list(set(text)))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for i, ch in enumerate(chars)}

# Encode text
encoded = torch.tensor([char2idx[c] for c in text], dtype=torch.long)

# Hyperparameters
vocab_size = len(chars)
embed_size = 64
hidden_size = 128
seq_length = 50
lr = 0.003
num_epochs = 20

# Model
class RNN(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.RNN(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embed(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden

model = RNN(vocab_size, embed_size, hidden_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# Training loop
for epoch in range(num_epochs):
    for i in range(0, len(encoded) - seq_length, seq_length):
        inputs = encoded[i:i+seq_length]
        targets = encoded[i+1:i+seq_length+1]

        inputs = inputs.unsqueeze(0)
        targets = targets.unsqueeze(0)

        outputs, _ = model(inputs)
        loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

# Text generation
def generate(model, start="T", length=200):
    model.eval()
    input = torch.tensor([[char2idx[start]]], dtype=torch.long)
    hidden = None
    result = [start]

    for _ in range(length):
        output, hidden = model(input, hidden)
        probs = torch.softmax(output[0, -1], dim=0)
        idx = torch.multinomial(probs, 1).item()
        char = idx2char[idx]
        result.append(char)
        input = torch.tensor([[idx]], dtype=torch.long)

    return "".join(result)

print("\nGenerated text:\n")
print(generate(model, start="T"))
