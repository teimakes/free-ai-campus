"""두 종류의 토크나이저를 같은 텍스트에 학습한다. 원저자의 노트북에서는 약 25초가 걸렸다."""

import os
import time
from minbpe import BasicTokenizer, RegexTokenizer

# 텍스트를 읽어 크기 512의 어휘를 학습한다.
text = open("tests/taylorswift.txt", "r", encoding="utf-8").read()

# 학습한 모델을 보관할 디렉터리를 만든다.
os.makedirs("models", exist_ok=True)

t0 = time.time()
for TokenizerClass, name in zip([BasicTokenizer, RegexTokenizer], ["basic", "regex"]):

    # 토크나이저를 만들고 진행 상황을 출력하며 학습한다.
    tokenizer = TokenizerClass()
    tokenizer.train(text, 512, verbose=True)
    # models에 이름.model과 이름.vocab 두 파일을 쓴다.
    prefix = os.path.join("models", name)
    tokenizer.save(prefix)
t1 = time.time()

print(f"Training took {t1 - t0:.2f} seconds")