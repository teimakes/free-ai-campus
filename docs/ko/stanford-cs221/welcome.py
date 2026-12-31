from edtrace import text, image, link, note

def main():
    text("## CS221 인공지능의 원리와 기법")
    image("images/course-staff.png", width=600)

    what_is_ai()
    about_this_course()
    what_is_this_program()


def what_is_ai():
    text("주변에서 볼 수 있는 인공지능의 예를 살펴봅시다.")
    text("- AI 비서: ChatGPT, Claude, Gemini, Grok")
    text("- 자율주행 차량: Waymo, Wayve")
    text("- 게임을 두는 프로그램: [Deep Blue](https://en.wikipedia.org/wiki/Deep_Blue_(chess_computer)), [AlphaGo](https://en.wikipedia.org/wiki/AlphaGo), [AlphaStar](https://en.wikipedia.org/wiki/AlphaStar_(software))")
    text("- 수학·프로그래밍 대회 문제 풀이: [IMO](https://x.com/OpenAI/status/1946594928945148246), [IOI](https://codeforces.com/blog/entry/134091), [ICPC](https://venturebeat.com/ai/google-and-openais-coding-wins-at-university-competition-show-enterprise-ai)")
    text("- 단백질의 3차원 구조 예측: [AlphaFold](https://deepmind.google/science/alphafold/)")

    text("그렇다면 인공지능을 어떻게 정의할 수 있을까요?")

    text("인공지능")
    text("- ‘인공’은 컴퓨터나 로봇에서 작동한다는 뜻입니다.")
    text("- 여기서 ‘지능’은 무엇을 뜻할까요?")

    text("사람이 하는 일에 빗대어 지능을 정의할 수도 있습니다.")
    text("여기서는 보다 일반적인 원리로 지능을 정의해 보겠습니다.")

    text("### 지능을 구성하는 능력")
    text("지능형 에이전트는 어떤 일을 할 수 있어야 할까요?")
    image("images/perceive-reason-act-learn.png", width=600)

    text("자율주행을 예로 들어 보겠습니다.")
    image("images/self-driving-image.png", width=400)

    text("**지각**은 주변에서 받은 입력을 처리하는 능력입니다.")
    text("- 시각 장면 이해")
    text("- 음성 인식")
    text("- 자연어 이해")

    text("**추론**은 기존 지식과 관측 결과로부터 세계에 관한 결론을 도출하는 능력입니다.")
    text("- 균일 비용 탐색: 행동의 결과가 정해진 환경")
    text("- 가치 반복: 불확실한 환경에서 의사결정")
    text("- 미니맥스: 상대가 있는 게임")
    text("- 확률적 추론: 베이즈 네트워크")

    text("**행동**은 외부 환경에 영향을 주는 출력을 내는 것입니다.")
    text("- 텍스트·이미지 생성")
    text("- 음성 합성")
    text("- 로봇을 이용한 물체 조작")

    text("**학습**은 경험을 이용해 에이전트를 갱신하는 과정입니다.")
    text("- 경사 하강법")
    text("- Q 학습(강화학습)")
    text("- 기댓값 최대화(베이즈 네트워크)")

    text("이 모든 과정에는 사용할 수 있는 자원의 한계가 있습니다.")
    text("- 계산 자원: 실행 시간, 메모리, 통신량")
    text("- 정보: 데이터와 경험, 주어진 상황에서 관측할 수 있는 입력")

    text("### 목표")
    text("**개발자**는 에이전트가 무엇을 달성하기를 원할까요?")
    text("- 에이전트는 명시적으로든 암묵적으로든 가치, 목표, 목적 함수 또는 효용 함수를 반영합니다.")
    text("- 정렬 문제는 에이전트에 반영된 목표를 개발자의 의도와 일치시키는 문제입니다.")
    text("- 예를 들어 원 강의는 유익한 답변, 사실과 다른 응답의 억제, 해로운 요청의 거절을 ChatGPT의 목표로 제시합니다.")

    text("사회는 에이전트가 어떤 영향을 미치기를 원할까요?")
    text("- 개인정보 보호, 저작권, 일자리, 불평등, 지정학이 관련됩니다.")
    text("- 누구의 관점을 사회의 관점으로 삼을지까지 고려해야 하는 사회기술적 문제입니다.")
    text("- 서로 다른 사람의 가치가 충돌할 수 있습니다.")
    text("- 소셜 미디어나 교육에서처럼 예상하지 못한 결과가 나타날 수 있습니다.")

    text("### 정리")
    text("- 지능을 구성하는 능력은 지각, 추론, 행동, 학습입니다.")
    text("- 계산 자원과 이용 가능한 정보에는 한계가 있습니다."), note("따라서 계산 자원과 데이터를 효율적으로 사용하는 알고리즘을 개발해야 합니다.")
    text("- 개발자의 목표: 원하는 과제를 수행하는 AI를 어떻게 만듭니까?")
    text("- 사회적 목표: 사회에 도움이 되는 AI를 어떻게 개발합니까?")


def about_this_course():
    text("수업의 학습 방식")
    text("- 경사 하강법처럼 여러 기술에 공통으로 쓰이는 원리를 익힙니다.")
    text("- 최근 사례도 다룹니다. 원 강의는 GPT-5의 ICPC 12문제 풀이를 예로 듭니다.")
    text("- 응용 프로그램을 직접 구현하며 배웁니다.")

    text("2025년 강의의 변경 사항")
    text("- 딥러닝, 가치 반복, 베이즈 네트워크 추론을 텐서 연산으로 구현합니다.")
    text("- 이번 학기에는 제약 충족 문제를 다루지 않습니다.")
    text("- 저작권, 공급망, 정책 등 인공지능의 사회적 영향을 더 자세히 다룹니다.")

    text("수업 규정, 과제와 일정은 다음 공식 사이트에 있습니다.")
    link("https://stanford-cs221.github.io/autumn2025/")


def what_is_this_program():
    text("이 파일은 실행형 강의입니다. 프로그램을 한 단계씩 실행하면서 설명과 계산 결과를 읽습니다.")
    
    text("다음 코드를 한 단계씩 실행해 보세요.")
    total = 0  # @inspect total
    for x in [1, 2, 3]:  # @inspect x
        total += x  # @inspect total

    text("- 함수 호출 구조에 따라 강의의 각 절과 세부 내용을 읽을 수 있습니다.")
    text("- 코드로 표현하면 문장이나 수식에서 생략할 수 있는 계산 절차를 명시할 수 있습니다.")
    text("- 인공지능을 실제로 만들 때에는 알고리즘을 코드로 구현해야 합니다.")
    text("- 화면 오른쪽 위의 도구 모음에서 표시 방식을 바꿀 수 있습니다.")


if __name__ == "__main__":
    main()
