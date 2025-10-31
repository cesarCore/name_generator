import torch
import torch.nn.functional as F

names = open("names.txt", 'r').read().splitlines()

chars = ['.'] + list('abcdefghijklmnopqrstuvwxyz')
stoi = {s: i for i, s in enumerate(chars)}
itos = {i: s for s, i in stoi.items()}
g = torch.Generator().manual_seed(2147483647)
learning_rate = 50

label, target = [], []

for n in names:
    n = ['.'] + list(n) + ['.']
    for char1, char2 in zip(n, n[1:]):
        ix1 = stoi[char1]
        ix2 = stoi[char2]

        label.append(ix1)
        target.append(ix2)
labels = torch.tensor(label)
targets = torch.tensor(target)
total = labels.shape[0]

weights = torch.randn((27,27), generator=g, requires_grad=True)

for k in range(100):
    # forward prop
    labels_encoded = F.one_hot(labels, num_classes=27).float()
    logits = labels_encoded @ weights
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)
    #calculating loss
    loss = -probs[torch.arange(total), targets].log().mean()
    print(f"Epoch {k + 1} loss :{loss.item():.4f}")

    # backward prop
    weights.grad = None
    loss.backward()

    # update weights
    weights.data += -learning_rate * weights.grad


#sampling
for _ in range(20):
    ix = 0
    name = []

    while True:
        logits = weights[ix]
        counts = logits.exp()
        probs = counts / counts.sum()
        ix = torch.multinomial(probs, num_samples=1,replacement=True, generator=g).item()
        name.append(itos[ix])
        if ix == 0:
            break
        
    print(''.join(name))