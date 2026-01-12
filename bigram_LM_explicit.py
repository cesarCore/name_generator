import torch

names = open("names.txt", 'r').read().splitlines()

N = torch.zeros((27, 27), dtype=torch.int32)
chars = ['.'] + list('abcdefghijklmnopqrstuvwxyz')
stoi = {s: i for i, s in enumerate(chars)}
itos = {i: s for s, i in stoi.items()}
g = torch.Generator().manual_seed(2147483647)



for n in names:
    n = ['.'] + list(n) + ['.']
    for char1, char2 in zip(n, n[1:]):
        row = stoi[char1]
        col = stoi[char2]

        N[row, col] += 1

P = (N + 1).float()
P /= P.sum(1, keepdim=True)

for i in range(5):
    out = []
    ix = 0
    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        if ix == 0:
            print(''.join(out))
            break
        out.append(itos[ix])
