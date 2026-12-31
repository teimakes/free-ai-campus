import torch
import torch.nn as nn
from torch.nn import functional as F

# 학습 설정
batch_size = 32 # 병렬로 처리할 독립적인 시퀀스 수
block_size = 8 # 다음 토큰을 예측할 때 참조할 최대 문맥 길이
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 입력에 나타나는 서로 다른 문자를 모은다.
chars = sorted(list(set(text)))
vocab_size = len(chars)
# 문자와 정수 사이의 대응표를 만든다.
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # 인코더는 문자열을 정수 목록으로 바꾼다.
decode = lambda l: ''.join([itos[i] for i in l]) # 디코더는 정수 목록을 문자열로 바꾼다.

# 훈련·검증 자료 분리
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # 앞쪽 90%는 훈련, 나머지는 검증에 쓴다.
train_data = data[:n]
val_data = data[n:]

# 데이터 불러오기
def get_batch(split):
    # 입력 x와 정답 y로 구성된 작은 배치를 만든다.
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

# 바이그램 모델
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # 현재 토큰에 해당하는 행에서 다음 토큰들의 로짓을 읽는다.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx와 targets의 모양은 모두 (B,T)이며 정수 텐서다.
        logits = self.token_embedding_table(idx) # (B,T,C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx는 현재 문맥의 토큰 번호를 담은 (B,T) 배열이다.
        for _ in range(max_new_tokens):
            # 다음 토큰의 로짓을 구한다.
            logits, loss = self(idx)
            # 마지막 시점의 예측만 가져온다.
            logits = logits[:, -1, :] # 결과의 모양은 (B,C)다.
            # 소프트맥스로 확률을 구한다.
            probs = F.softmax(logits, dim=-1) # (B, C)
            # 분포에서 토큰 한 개를 뽑는다.
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # 새 토큰을 현재 시퀀스 뒤에 붙인다.
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel(vocab_size)
m = model.to(device)

# PyTorch 옵티마이저 생성
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # 일정 단계마다 훈련·검증 손실을 계산한다.
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 학습에 사용할 배치를 뽑는다.
    xb, yb = get_batch('train')

    # 손실을 계산한다.
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# 학습한 모델로 텍스트를 생성한다.
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
