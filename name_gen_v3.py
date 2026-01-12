import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

g = torch.Generator().manual_seed(2147483647)


# building the dataset
names = open('names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(names))))
ctoi = {c:i + 1 for i, c in enumerate(chars)}
ctoi['.'] = 0
itoc = {i:c for c, i in ctoi.items()}

block_size = 3
X, Y = [], []

for name in names:
    context = [0] * block_size
    for c in name + '.':
        X.append(context)
        Y.append(ctoi[c])
        context = context[1:] + [ctoi[c]]
X = torch.tensor(X)
Y = torch.tensor(Y)

# spliting training data
random.seed(42)
random.shuffle(names)
idx1 = int(0.8 * len(names))
idx2 = int(0.9 *len(names))

x_trn, y_trn = X[:idx1], Y[:idx1]
x_val, y_val = X[idx1:idx2], Y[idx1:idx2]
x_tst, y_tst = X[idx2:], Y[idx2:]

# initianlizing parameters
C = torch.randn((len(ctoi), 3), generator=g)

W1 = torch.randn((9, 150), generator=g)
b1 = torch.randn(150, generator=g)

W2 =torch.randn((150, len(ctoi)), generator=g)
b2 = torch.randn(len(ctoi), generator=g)

params = [C, W1, b1, W2, b2]

for p in params:
    p.requires_grad_(True)

lr = [0.1, 0.01]
loss_i = []
step_i = []


# training NN
for i in range(200000):

    ix = torch.randint(0, x_trn.shape[0], (1000,))

    # forward pass
    embedding_matrix = C[x_trn[ix]]
    h = torch.tanh(embedding_matrix.view(-1, 9) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, y_trn[ix])

    # backward pass
    for p in params:
        p.grad = None
    loss.backward()

    # update with learning rate decay
    if i < 100000:
        for p in params:
            p.data += -lr[0] * p.grad
    else:
        for p in params:
            p.data += -lr[1] * p.grad

    # track stats
    loss_i.append(loss.log10().item())
    step_i.append(i)

    if i % 40000 == 0:
        print(f"Epoch {i // 40000}/5 [{"=" * ((i // 40000) * 10)}-{"-" * ((50 - (i // 40000) * 10) - 1)}]")

# evaluating model
embedding_matrix = C[x_trn]
h = torch.tanh(embedding_matrix.view(-1, 9) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, y_trn)
print(f"training loss: {loss.item()}")

embedding_matrix = C[x_val]
h = torch.tanh(embedding_matrix.view(-1, 9) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, y_val)
print(f"validation loss: {loss.item()}")

# plotting loss
plt.plot(step_i, loss_i)
plt.show()

# sampling names
for _ in range(10):
    context = [0] * block_size
    name = []
    while True:
        embedding_matrix = C[torch.tensor([context])]
        h = torch.tanh(embedding_matrix.view(-1, 9) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()
        name.append(itoc[ix])
        context = context[1:] + [ix]
        if ix == 0:
            break

    print(''.join(name))