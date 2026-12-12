
import torch
import torch.nn as nn
from torch.nn import functional as F
from batch_loader import get_batch
torch.manual_seed(1337)
import tiktoken

# Load the same tokenizer
enc = tiktoken.get_encoding("gpt2")

# Get vocabulary size dynamically
vocab_size = enc.n_vocab


# Get training batch
xb, yb = get_batch("train")

# Get validation batch
xv, yv = get_batch("val")

print("Training input:", xb.shape)
print("Training target:", yb.shape)


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Convert each token into a smaller vector
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            128
        )

        # Convert the vector into vocabulary-sized logits
        self.lm_head = nn.Linear(
            128,
            vocab_size
        )

    def forward(self, idx, targets=None):

        embeddings = self.token_embedding_table(idx)
        logits = self.lm_head(embeddings)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    
    def generate(self, idx, max_new_token):

        for _ in range(max_new_token):

            # Get predictions
            logits, loss = self(idx)

            # Get predictions for the last token only
            logits = logits[:, -1, :]

            # Convert scores into probabilities
            probs = F.softmax(logits, dim=-1)

            # Randomly select the next token
            next_token = torch.multinomial(probs, num_samples=1)

            # Add the new token to the sequence
            idx = torch.cat((idx, next_token), dim=1)

        return idx

# Initialize model
model = BigramLanguageModel(vocab_size)

print("Vocabulary size:", vocab_size)
print("Model initialized successfully!")

logits, loss = model(xb,yb)

print(logits.shape)
print(loss)


optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3 )

batch_size = 32
for step in range(100):

    xb, yb = get_batch('train')

    logits, loss = model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    print(loss.item())

