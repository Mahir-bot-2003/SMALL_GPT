
import torch
import torch.nn as nn
from torch.nn import functional as F
from batch_loader import get_batch
torch.manual_seed(1337)
import tiktoken


batch_size = 32 
block_size = 8 
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
eval_iters = 200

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

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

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


optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# generate from the model
context = torch.zeros((1, 1), dtype=torch.long)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))