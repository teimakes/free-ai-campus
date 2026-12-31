from pathlib import Path
from config import get_config, latest_weights_file_path 
from model import build_transformer
from tokenizers import Tokenizer
from datasets import load_dataset
from dataset import BilingualDataset
import torch
import sys

def translate(sentence: str):
    # 연산 장치, 토크나이저, 모델을 준비합니다.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    config = get_config()
    tokenizer_src = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_src']))))
    tokenizer_tgt = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_tgt']))))
    model = build_transformer(tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size(), config["seq_len"], config['seq_len'], d_model=config['d_model']).to(device)

    # 학습된 가중치를 불러옵니다.
    model_filename = latest_weights_file_path(config)
    state = torch.load(model_filename)
    model.load_state_dict(state['model_state_dict'])

    # 입력이 숫자이면 시험 집합에서 해당 번호의 문장을 사용합니다.
    label = ""
    if type(sentence) == int or sentence.isdigit():
        id = int(sentence)
        ds = load_dataset(f"{config['datasource']}", f"{config['lang_src']}-{config['lang_tgt']}", split='all')
        ds = BilingualDataset(ds, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
        sentence = ds[id]['src_text']
        label = ds[id]["tgt_text"]
    seq_len = config['seq_len']

    # 문장을 번역합니다.
    model.eval()
    with torch.no_grad():
        # 인코더 출력을 미리 계산해 다음 토큰을 생성할 때마다 재사용합니다.
        source = tokenizer_src.encode(sentence)
        source = torch.cat([
            torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64), 
            torch.tensor(source.ids, dtype=torch.int64),
            torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64),
            torch.tensor([tokenizer_src.token_to_id('[PAD]')] * (seq_len - len(source.ids) - 2), dtype=torch.int64)
        ], dim=0).to(device)
        source_mask = (source != tokenizer_src.token_to_id('[PAD]')).unsqueeze(0).unsqueeze(0).int().to(device)
        encoder_output = model.encode(source, source_mask)

        # 문장 시작 토큰으로 디코더 입력을 초기화합니다.
        decoder_input = torch.empty(1, 1).fill_(tokenizer_tgt.token_to_id('[SOS]')).type_as(source).to(device)

        # 원문과 번역을 시작하는 입력을 출력합니다.
        if label != "": print(f"{f'ID: ':>12}{id}") 
        print(f"{f'SOURCE: ':>12}{sentence}")
        if label != "": print(f"{f'TARGET: ':>12}{label}") 
        print(f"{f'PREDICTED: ':>12}", end='')

        # 토큰을 하나씩 생성해 번역문을 만듭니다.
        while decoder_input.size(1) < seq_len:
            # 목표 문장에 쓸 마스크를 만들고 디코더 출력을 계산합니다.
            decoder_mask = torch.triu(torch.ones((1, decoder_input.size(1), decoder_input.size(1))), diagonal=1).type(torch.int).type_as(source_mask).to(device)
            out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

            # 출력 투영으로 다음 토큰의 점수를 구합니다.
            prob = model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

            # 새로 번역한 토큰을 출력합니다.
            print(f"{tokenizer_tgt.decode([next_word.item()])}", end=' ')

            # 모델이 문장 종료 토큰을 예측하면 멈춥니다.
            if next_word == tokenizer_tgt.token_to_id('[EOS]'):
                break

    # 토큰 ID를 토큰으로 변환합니다.
    return tokenizer_tgt.decode(decoder_input[0].tolist())
    
# 명령행 인수에서 문장을 읽습니다.
translate(sys.argv[1] if len(sys.argv) > 1 else "I am not a very good a student.")