import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4 # self attention cannot tolerate very very high learning rates
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embed = 384
n_head = 6
n_layer = 6 # number of transformer blocks
dropout = 0.2 # since we are scaling up to prevent overfitting we need some regularization 
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('datasets/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
# token embedding part
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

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

class Head(nn.Module):
    """ one head of self-attention """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x) # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)

        # compute attention scores("affinities")
        # scaled attention since it is normalized
        wei = q @ k.transpose(-2, -1) * C**-0.5 # normalized by the square root of the n_embed(C)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # B, T, T -> decoder block (future does not communicate to past)
        wei = F.softmax(wei, dim = -1) # B, T, T
        wei = self.dropout(wei)

        # perform weighted aggregation of the values
        v = self.value(x) # (B, T, head_size)
        
        out = wei @ v # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)

        return out

    
# Multihead attention (run multiple self attention blocks in parallel)
class MultiHeadAttention(nn.Module):
    """ Multiple head of self-attention in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size=head_size) for _ in range(num_heads)])
        self.project = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # dim -1 means we are concatanating over the channel dimension 
        return self.dropout(self.project(out))

class FeedForward(nn.Module):
    """ a simple linear layer followed by a non linearity """

    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed), # here 4 comes from the paper
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """ 
    intersperses the communication and computation
    communication -> multi-attention heads
    computation -> feed forward
    """

    def __init__(self, num_heads, n_embed):
        super().__init__()
        self.sa_heads = MultiHeadAttention(num_heads=num_heads, head_size=n_embed // num_heads)
        self.ffwrd = FeedForward(n_embed=n_embed)

        # per token feature, normalizes the features per token unit gaussian
        self.layer_norm1 = nn.LayerNorm(n_embed)
        self.layer_norm2 = nn.LayerNorm(n_embed)

    
    def forward(self, x):
        # doing only multi headed attention and feed forward layer is good but not enough,
        # as the network gets longer and longer the optimization does not work as good 
        # so we add skip connection so that gradient can flow unimpeded.
        x = x + self.sa_heads(self.layer_norm1(x))
        # we went too fast calculating the logits, the tokens looked at each other but
        # did not have time to think on what to make of it, hence we are adding feed forward layer
        x = x + self.ffwrd(self.layer_norm2(x)) # this is per token level 
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # we have embeddings for each element in our vocabulary, encodes the identity of these tokens
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)

        # other than the identity of the token, we also care about the position of each token in the block
        self.position_embedding_table = nn.Embedding(block_size, n_embed) # so each position from 0 to block_size - 1 will also get its own embedding vector

        # then once we are done we should also get logits, so for each element we predict the next element by looking at these logits. 
        # So we have a probablity assigned to each token in our vocabulary hence we are going from a token embedding to the vocab size 
        self.lm_head = nn.Linear(n_embed, vocab_size)


        self.blocks = nn.Sequential(*[TransformerBlock(num_heads=n_head, n_embed=n_embed) for _ in range(n_layer)])
        self.layer_norm_final = nn.LayerNorm(n_embed)

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        token_embeddings = self.token_embedding_table(idx) # (B,T,C) -> C = n_embed
        pos_embeddings = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)

        x =  token_embeddings + pos_embeddings # (B, T, C) -> broadcasting happens while summing (B, T, C) + (T, C)
        
        x = self.blocks(x)
        x = self.layer_norm_final(x)
        
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, _ = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel()
m = model.to(device)

# create a PyTorch optimizer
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
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))