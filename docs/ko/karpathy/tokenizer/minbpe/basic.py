"""UTF-8 바이트를 처리하는 BPE 토크나이저. GPT-2의 인코딩 절차를 따르며 정규식 분할과 특수 토큰은 처리하지 않는다. 원본 구현은 https://github.com/openai/gpt-2/blob/master/src/encoder.py 에 있다."""

from .base import Tokenizer, get_stats, merge


class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # 주어진 텍스트를 전처리한다.
        text_bytes = text.encode("utf-8") # 원래의 바이트열
        ids = list(text_bytes) # 0~255인 정수의 목록

        # 가장 자주 나타나는 쌍을 반복해서 합쳐 새 토큰을 만든다.
        merges = {} # (int, int) -> int
        vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes
        for i in range(num_merges):
            # 서로 이웃한 토큰 쌍의 출현 횟수를 센다.
            stats = get_stats(ids)
            # 가장 많이 나온 쌍을 선택한다.
            pair = max(stats, key=stats.get)
            # 아직 쓰지 않은 다음 번호를 새 토큰에 배정한다.
            idx = 256 + i
            # ids에 나타난 선택된 쌍을 idx로 바꾼다.
            ids = merge(ids, pair, idx)
            # 병합 규칙을 저장한다.
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            # 진행 상황 출력
            if verbose:
                print(f"merge {i+1}/{num_merges}: {pair} -> {idx} ({vocab[idx]}) had {stats[pair]} occurrences")

        # 학습한 값을 객체에 보관한다.
        self.merges = merges # 인코딩에 사용한다.
        self.vocab = vocab   # 디코딩에 사용한다.

    def decode(self, ids):
        # 토큰 번호 목록을 Python 문자열로 바꾼다.
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def encode(self, text):
        # 문자열을 토큰 번호 목록으로 바꾼다.
        text_bytes = text.encode("utf-8") # 원래의 바이트열
        ids = list(text_bytes) # 0~255인 정수의 목록
        while len(ids) >= 2:
            # 가장 먼저 학습된 병합 쌍을 찾는다.
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            # 적용할 규칙이 없으면 모든 쌍의 우선순위 값이 무한대다.
            # 이 경우 min은 순회 순서의 첫 쌍을 반환하므로
            # 그 쌍에 실제 병합 규칙이 있는지 별도로 확인한다.
            # 규칙 집합에 없는 쌍을 만나면 종료한다.
            if pair not in self.merges:
                break # 더 합칠 쌍이 없다.
            # 가장 낮은 병합 순위를 가진 쌍을 합친다.
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids
