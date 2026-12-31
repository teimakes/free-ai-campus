from edtrace import text, image, link
from util import article_link


def main():
    link("https://stanford-cs221.github.io/autumn2023/modules/module.html#include=general%2Fhistory.js&slideId=turing&level=0&mode=print6pp", title="Slides from Autumn 2023")

    turing_test()

    text("인공지능의 역사를 기호주의, 신경망, 통계적 학습의 세 전통으로 살펴봅니다.")
    image("images/symbolic-neural-statistical.png", width=500)

    symbolic_ai()
    neural_ai()
    statistical_ai()

    foundation_models()
    parting_thoughts()


def turing_test():
    text("1950년 앨런 튜링은")
    image("images/alan-turing.jpg", width=150)
    text("다음 논문을 발표했습니다.")
    image("images/turing-1950-paper.jpg", width=300)

    text("튜링은 ‘기계가 생각할 수 있는가?’라고 물었습니다.")
    text("어떤 관찰을 통해 판단할 수 있을까요?")
    text("튜링은 모방 게임을 제시했습니다. 오늘날 튜링 검사라고 부릅니다.")
    image("images/turing-test.jpg", width=200)

    text("철학적 질문을 관찰 가능한 검사로 바꿨다는 데 의미가 있습니다.")
    text("어떤 방법으로 검사를 통과할지는 열어 두었습니다. 학습을 쓸 수도, 논리를 쓸 수도 있습니다.")


def symbolic_ai():
    text("1956년 존 매카시가 다트머스 대학에서 워크숍을 열었습니다.")
    image("images/dartmouth.jpg", width=100)
    text("- 섀넌과 민스키 등 당시의 연구자들이 모였습니다.")
    text("- 두 달 동안 연구 문제에서 뚜렷한 진전을 이루겠다는 목표를 세웠습니다.")
    text("- 이 연구를 가리키는 ‘인공지능’이라는 이름을 제안했습니다.")

    text("1952년 아서 새뮤얼이 체커 프로그램을 개발했습니다.")
    text("- 프로그램이 평가 함수의 가중치를 학습했습니다.")
    text("- 실력이 좋은 아마추어 수준에서 게임을 했습니다.")

    text("1955년 뉴얼과 사이먼이 논리 이론가(Logic Theorist)를 개발했습니다.")
    text("- 탐색과 휴리스틱을 사용했습니다.")
    text("- 《수학 원리》에 실린 정리의 새로운 증명을 찾아냈습니다.")

    text("당시 연구자들의 기대")
    text("- 허버트 사이먼은 20년 안에 기계가 사람이 할 수 있는 일을 모두 할 수 있으리라고 예측했습니다.")
    text("- 마빈 민스키는 10년 안에 인공지능의 문제들이 상당 부분 해결될 것으로 예상했습니다.")
    text("- 클로드 섀넌은 미래에는 기계와 인간의 관계가 지금의 인간과 개의 관계처럼 될 수 있다고 말하며 기계 편을 들었습니다.")

    text("초기 결과는 이런 기대에 미치지 못했습니다.")
    text("초기 기계번역의 한계를 설명할 때 자주 인용되지만 실제 실험 기록으로 확인된 예는 아닌 일화입니다.")
    text("- 영어 원문은 ‘마음은 간절하나 육신이 약하다’는 뜻입니다. *The spirit is willing but the flesh is weak.*")
    text("- 중간에 러시아어로 번역합니다.")
    text("- 영어로 되옮기자 ‘보드카는 좋지만 고기는 상했다’는 뜻의 문장이 나왔다는 이야기입니다.")
    
    text("1966년 ALPAC 보고서 이후 미국의 기계번역 연구 지원이 크게 줄었습니다. 강의에서는 이를 첫 번째 인공지능 연구 침체기와 연결합니다.")

    text("어떤 제약이 있었을까요?")
    text("두 가지 제약")
    text("- 탐색 공간은 지수적으로 커졌고 당시 하드웨어의 연산 능력은 이를 감당하기 어려웠습니다.")
    text("- 언어와 세계에 관한 단어, 물체, 개념이 많아 필요한 정보를 모두 표현하기 어려웠습니다.")
    text("존 매카시 등의 연구가 컴퓨터 과학에 남긴 성과")
    text("- 프로그래밍 언어 Lisp를 개발했습니다.")
    text("- 가비지 컬렉션으로 더는 사용하지 않는 메모리를 자동으로 회수할 수 있게 했습니다.")
    text("- 시분할로 여러 사용자가 한 컴퓨터를 함께 쓸 수 있게 했습니다.")

    text("1970~1980년대의 지식 기반 시스템")
    image("images/knowledge-key.jpg"),
    text("전문가 시스템은 특정 분야 전문가의 지식을 규칙으로 표현합니다."),
    image("images/mycin-rule.png")
    text("시스템의 예")
    text("- DENDRAL은 질량분석 결과로 분자 구조를 추론했습니다.")
    text("- MYCIN은 혈액 감염 진단과 항생제 선택을 보조하는 연구 시스템이었습니다.")
    text("- XCON은 고객 주문을 부품 구성 명세로 변환했습니다.")

    text("성과")
    text("- 분야 지식을 넣어 필요한 정보를 보충하고 탐색에 드는 계산을 줄였습니다.")
    text("- 일부 전문가 시스템은 실제 산업 현장에서 쓰였습니다.")
    text("한계")
    text("- 결정적인 규칙만으로 현실의 불확실성을 다루기 어려웠습니다.")
    text("- 규칙이 많아지면서 작성과 유지보수가 복잡해졌습니다.")

    text("1987년 무렵 Lisp 전용 컴퓨터 시장이 위축되면서 두 번째 인공지능 연구 침체기가 시작됐습니다.")


def neural_ai():
    text("인공 신경망")
    text("- 1943년 매컬러와 피츠는 신경 회로와 수리 논리를 연결하는 인공 뉴런 모형을 제안했습니다.")
    text("- 1949년 헵은 함께 활성화되는 세포 사이의 연결이 강화된다는 학습 원리를 제시했습니다.")
    text("- 1958년 로젠블랫은 선형 분류기를 학습하는 퍼셉트론 알고리즘을 제시했습니다.")
    text("- 1959년 위드로와 호프가 선형 회귀를 수행하는 ADALINE 장치를 개발했습니다.")
    text("- 1969년 민스키와 페퍼트의 《퍼셉트론》은 단층 선형 모델로 XOR를 풀 수 없음을 다뤘고, 이후 신경망 연구가 위축됐습니다.")

    text("연결주의 연구의 재개")
    text("- 1980년 후쿠시마는 영상 인식용 네오코그니트론을 제안했습니다. 합성곱 신경망의 선행 연구입니다.")
    text("- 1986년 루멜하트, 힌턴, 윌리엄스가 다층 신경망을 학습하는 역전파 방법을 널리 알렸습니다.")
    text("- 1989년 르쿤 등이 합성곱 신경망을 미국 우편번호 필기 인식에 적용했습니다.")

    text("신경망은 훈련이 어려워 2000년대 한동안 다른 방법에 비해 관심이 적었습니다.")

    text("딥러닝")
    text("- 2006년 힌턴 등이 깊은 신경망을 층별로 비지도 사전학습하는 방법을 제시했습니다.")
    text("- 2009년 무렵 신경망을 이용한 음성 인식의 성능 개선이 연구 방향에 영향을 주었습니다.")
    text("- 2012년 AlexNet이 영상 인식 성능을 크게 높이면서 컴퓨터 비전 분야의 연구가 바뀌었습니다.")
    text("- 2014년 기계번역에 시퀀스 투 시퀀스 모델을 사용했습니다."), link("https://arxiv.org/abs/1409.3215")
    text("- 2014년 Adam 옵티마이저가 제안됐습니다."), link("https://arxiv.org/abs/1412.6980")
    text("- 2015년 기계번역에 어텐션을 적용한 연구가 발표됐습니다."), link("https://arxiv.org/abs/1409.0473")
    text("- 2016년 심층 강화학습을 사용한 AlphaGo가 바둑 기사 이세돌과의 대국에서 승리했습니다.")
    text("- 2017년 기계번역용 Transformer 구조가 발표됐습니다."), link("https://arxiv.org/abs/1706.03762")


def statistical_ai():
    text("인공지능이라는 명칭 이전과 주변 분야에서 나온 방법")
    text("- 1800년대 초 가우스와 르장드르의 최소제곱법과 선형 회귀")
    text("- 1936년 피셔의 선형 판별 방법")
    text("- 1951년 로빈스와 먼로의 확률적 근사와 확률적 경사하강법")
    text("- 1956년 다익스트라의 최단 경로 탐색과 균일 비용 탐색")
    text("- 1957년 벨먼의 마르코프 결정 과정")

    text("통계적 기계학습")
    text("- 1985년 무렵 펄의 베이즈 네트워크 연구는 불확실한 조건에서의 추론을 다뤘습니다.")
    text("- 1995년 코르테스와 바프니크의 서포트 벡터 머신은 통계적 학습 이론에 기반을 두고 훈련하기 쉬워 널리 쓰였습니다.")
    text("- 1999년 무렵 조던과 야콜라 등이 변분 추론 방법을 알렸습니다.")
    text("- 2001년 래퍼티, 매컬럼, 페레이라는 구조화된 출력을 예측하는 조건부 무작위장(CRF)을 제안했습니다.")
    text("- 2003년 블라이, 응, 조던은 계층 구조와 매개변수의 불확실성을 나타내는 주제 모형을 발표했습니다.")


def foundation_models():
    text("### 사전학습 언어 모델")
    text("- ELMo는 LSTM으로 사전학습한 문맥 표현을 다른 과제에 활용했습니다."), link("https://arxiv.org/abs/1802.05365")
    text("- BERT는 Transformer를 사전학습하고 개별 과제에 맞게 미세조정했습니다."), link("https://arxiv.org/abs/1810.04805")
    text("- Google의 T5는 여러 과제를 텍스트 입력에서 텍스트 출력을 만드는 문제로 통일했습니다. 예시는 110억 매개변수 모델입니다."), link("https://arxiv.org/abs/1910.10683")
    image("images/t5.png", width=400)

    text("### 모델 규모 확대")
    text("- GPT-2는 유창한 텍스트를 생성하고 일부 과제를 별도 예시 없이 수행할 가능성을 보여 주었습니다."), link("https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf", title="[Radford+ 2019]")
    text("- 스케일링 법칙 연구는 규모를 키울 때의 성능 변화를 측정하고 예측했습니다."), link("https://arxiv.org/abs/2001.08361")
    text("- 가중치가 공개되지 않은 GPT-3는 프롬프트 안의 예시를 활용하는 문맥 내 학습을 보여 주었습니다."), link("https://arxiv.org/abs/2005.14165")
    text("- Chinchilla 연구는 주어진 연산량에서 모델 크기와 훈련 토큰 수를 어떻게 배분할지 다뤘습니다."), link("https://arxiv.org/abs/2203.15556")
    text("- Llama 3"), link("https://arxiv.org/abs/2407.21783")
    text("- DeepSeek-V3"), link("https://arxiv.org/abs/2412.19437")

    text("### 추론")
    text("- 복잡한 질문에 답하려면 여러 중간 단계를 처리해야 할 수 있습니다.")
    text("- 일부 언어 모델은 최종 응답을 생성하기 전에 중간 추론 과정을 계산합니다.")
    text("- 강의에서 든 예는 OpenAI의 o 계열과 DeepSeek-R1입니다.")

    text("### 인공지능의 산업화")
    image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/cc/Industrialisation.jpg/440px-Industrialisation.jpg", width=400)

    text("강의에서 인용한 보도는 GPT-4의 매개변수 수를 약 1조 8천억 개로 추정합니다. 공식 공개 수치로 확인된 값은 아닙니다."), article_link("https://www.hpcwire.com/2024/03/19/the-generative-ai-future-is-now-nvidias-huang-says")
    text("강의는 GPT-4 훈련 비용을 약 1억 달러로 추정한 보도를 인용합니다."), article_link("https://www.wired.com/story/openai-ceo-sam-altman-the-age-of-giant-ai-models-is-already-over/")
    text("강의는 xAI가 Grok 훈련용 클러스터를 H100 GPU 20만 개 규모로 확장하려 했다는 당시 보도를 인용합니다."), article_link("https://www.tomshardware.com/pc-components/gpus/elon-musk-is-doubling-the-worlds-largest-ai-gpu-cluster-expanding-colossus-gpu-cluster-to-200-000-soon-has-floated-300-000-in-the-past")
    text("강의는 Stargate가 4년에 걸쳐 5천억 달러를 투자한다는 발표를 인용합니다."), article_link("https://openai.com/index/announcing-the-stargate-project/")

    text("일부 대규모 상용 모델의 세부 훈련 방법은 공개되지 않습니다.")
    text("GPT-4 기술 보고서의 공개 범위에 관한 설명"), link("https://arxiv.org/abs/2303.08774"), text(":")
    image("images/gpt4-no-details.png", width=600)

    text("인공지능 연구 결과는 기업과 공공 정책의 결정에도 영향을 줍니다.")
    text("아직 해결하지 못한 연구 문제가 많습니다.")


def parting_thoughts():
    text("연구 전통 사이의 논쟁")
    text("- 민스키와 페퍼트는 기호주의를 지지했습니다. 이들의 단층 퍼셉트론 비판은 당시 신경망 연구에 영향을 미쳤습니다.")
    text("- 2000년대에 통계적 기계학습 연구자 일부는 신경망의 전망을 낮게 평가했습니다.")

    text("서로 다른 연구 방법의 연결")
    text("- 매컬러와 피츠의 인공 뉴런 연구는 논리 연산을 회로로 구현하는 문제를 다뤘습니다.")
    text("- 바둑의 규칙은 기호로 표현할 수 있고 강한 바둑 프로그램은 심층 신경망을 활용합니다.")
    text("- 딥러닝 연구는 지각에서 출발해 기호주의가 다뤄 온 추론 문제로 범위를 넓혔습니다.")

    text("세 전통이 인공지능 연구에 기여한 내용")
    text("- 기호주의 연구는 추론과 문제 해결이라는 연구 목표를 제시했습니다.")
    text("- 신경망 연구는 학습 가능한 모델 구조를 제공했습니다.")
    text("- 통계적 연구는 최적화와 일반화를 분석할 방법을 제공했습니다.")

    text("이 강의에서는 세 전통에서 나온 방법을 모두 살펴봅니다.")


if __name__ == "__main__":
    main()
