from functools import partial
from typing import Any
from edtrace import text, image, link
import numpy as np
from reinforcement_learning import SARSA, RLAlgorithm, walk_tram_policy
from mdp import MDP, Policy, FlakyTramMDP, get_action_successors
from collections import defaultdict
from util import set_random_seed


def main():
    text("지난 시간에는 두 사람이 플레이하는 제로섬 게임을 다뤘습니다.")
    review_games()
    text("이번에는 강화학습의 시간차 학습(TD 학습)으로 평가 함수를 학습합니다.")

    td_learning_motivation()
    td_learning()
    td_learning_for_games()
    historical_examples()

    text("이후 다룰 내용")
    text("- 번갈아 행동하는 게임에서 동시에 행동하는 게임으로 확장합니다.")
    text("- 제로섬에서 비제로섬으로 범위를 넓힙니다.")

    
def review_games():
    text("기본 원리는 미니맥스이며, 확률적 선택이 있는 경우의 기댓값도 다룰 수 있습니다.")
    image("images/minimax.png", width=500)
    text("미니맥스 탐색을 빠르게 하는 방법")
    text("- 알파-베타 가지치기는 정확한 결과를 유지하며 일부 분기를 생략합니다.")
    text("- 평가 함수는 끝까지 탐색하지 않고 상태의 가치를 근사합니다.")
    image("images/eval-functions-chess.png", width=500)
    text("앞에서는 휴리스틱을 직접 정했습니다. 평가 함수를 경험으로 학습할 수 있을까요?")


def td_learning_motivation():
    text("V_π(s)는 상태 s에서 정책 π를 따를 때의 기대 효용입니다.")
    text("Q_π(s, a)는 상태 s에서 행동 a를 택한 후 정책 π를 따를 때의 기대 효용입니다.")

    text("강화학습에서 배운 SARSA를 떠올려 봅시다.")
    text("- 온폴리시(on-policy) 방식으로 현재 실행하는 정책의 Q_π(s, a)를 추정합니다.")
    text("- 부트스트래핑에서는 즉시 보상과 추정한 미래 보상의 합을 목표값으로 사용합니다.")
    image("images/sarsa-algorithm.png", width=500)
    rl = SARSA(exploration_policy=partial(walk_tram_policy, 6), epsilon=0.4, discount=1, learning_rate=0.1)
    rl.get_action(state=1)
    rl.incorporate_feedback(state=1, action="walk", reward=-1, next_state=2, is_end=False)
    rl.get_action(state=2)
    rl.incorporate_feedback(state=2, action="walk", reward=-1, next_state=3, is_end=False)
    rl.get_action(state=3)
    rl.incorporate_feedback(state=3, action="tram", reward=-2, next_state=6, is_end=True)
    text("**정책 개선**은 π_new(s) = argmax_a Q_π(s, a)로 표현합니다.")
    text("현재 정책의 Q값을 알면 각 상태에서 Q값이 가장 큰 행동을 고르는 정책을 만들 수 있습니다.")

    text("마르코프 결정 과정의 정책 평가 식을 다시 봅니다.")
    text("- V_π(s) = Q_π(s, π(s))")
    text("- Q_π(s, a) = Σ_s' T(s, a, s') (R(s, a, s') + γ V_π(s'))")
    text("V_π(s)만 알고 있을 때 행동을 선택하는 정책을 계산할 수 있을까요?")
    text("답은 π_new(s) = argmax_a Σ_s′ T(s, a, s′) [R(s, a, s′) + γ V_π(s′)]입니다.")
    text("이 계산에는 MDP의 전이 확률 T와 보상 R에 관한 지식이 필요합니다.")

    text("규칙이 알려진 게임에서는 T와 R을 알고 있습니다.")
    text("이 예처럼 전이가 결정적이고 중간 보상이 없으면 선택식이 단순해집니다.")
    text("π_new(s) = argmax_a V_π(Succ(s, a))")

    text("이미 MDP를 안다면 가치 반복으로 직접 풀면 되지 않을까요?")
    text("가능한 상태 수가 지수적으로 늘어나면 전체 상태를 계산하는 비용이 너무 큽니다.")

    text("그래서 여기서는 경험에서 학습하는 강화학습을 씁니다.")
    text("이 예에서 어려운 점은 MDP 규칙을 모른다는 데 있지 않습니다.")
    text("상태가 너무 많아 일일이 계산할 수 없다는 점입니다.")
    

def td_learning():
    link("https://stanford-cs221.github.io/autumn2023/modules/module.html#include=games%2Ftd-learning.js&mode=print6pp", title="[Autumn 2023 lecture]")

    text("TD 학습은 V_π를, SARSA는 Q_π를 추정한다는 점에서 대응합니다.")

    text("SARSA의 Q_π(s, a)는 각 행동의 가치를 알려 줍니다.")
    text("이 TD 예제의 V_π(s)는 상태의 가치를 알려 줍니다. 행동을 취한 뒤의 상태를 규칙으로 계산할 수 있습니다.")

    text("함수 근사를 가정합니다. 가중치 w를 사용하는 V(s; w)로 V_π(s)를 추정합니다.")
    text("심층 강화학습에서는 상태 가치를 근사하는 신경망을 가치망이라고 부릅니다.")

    text("갱신 방법")
    text("- 한 번의 경험 (s, a, r, s′)을 얻습니다.")
    text("- 현재 상태의 가치를 V(s; w)로 예측합니다.")
    text("- 목표값은 r + γ V(s′; w)로 둡니다.")
    text("- 제곱 오차는 L(w) = [V(s; w) − (r + γ V(s′; w))]²입니다.")
    text("- 목표값을 고정해 현재 예측에 대한 기울기를 구하고 w ← w − α ∇_w L(w)로 갱신합니다.")

    image("images/td-algorithm.png", width=500)

    text("운행에 실패할 수 있는 전차 MDP 예제로 TD 학습을 구현합니다.")
    set_random_seed(1)
    mdp = FlakyTramMDP(num_locs=6, failure_prob=0.1)
    policy = partial(walk_tram_policy, 6)
    # Note that TDLearning needs knowledge of the MDP to compute the policy (for policy improvement)
    rl = TDLearning(mdp=mdp, exploration_policy=policy, epsilon=0.2, discount=1, learning_rate=0.1)  # @stepover
    rl.get_action(state=1)
    rl.incorporate_feedback(state=1, action="walk", reward=-1, next_state=2, is_end=False)
    rl.get_action(state=2)  # @stepover
    rl.incorporate_feedback(state=2, action="walk", reward=-1, next_state=3, is_end=False)  # @stepover
    rl.get_action(state=3)  # @stepover
    rl.incorporate_feedback(state=3, action="tram", reward=-2, next_state=6, is_end=True)  # @stepover

    text("정리")
    text("- TD 학습은 경험 (s, a, r, s′)에서 V_π(s)를 추정합니다.")
    text("- 실제 정책이 선택한 행동의 경험을 쓰는 온폴리시 예제입니다.")
    text("- 다음 상태의 가치 추정치를 목표에 사용하는 부트스트래핑을 합니다.")


class TDLearning(RLAlgorithm):
    """Implements the TD learning algorithm."""
    def __init__(self, mdp: MDP, exploration_policy: Policy, epsilon: float, discount: float, learning_rate: float):
        self.mdp = mdp
        self.exploration_policy = exploration_policy
        self.epsilon = epsilon
        self.discount = discount
        self.learning_rate = learning_rate
        self.V = defaultdict(float)

    def get_action(self, state: Any) -> Any:
        """Use MDP to compute Q_π(s, a) from V_π(s)."""
        if np.random.random() < self.epsilon:
            return self.exploration_policy(state)
        else:
            return self.pi(state)

    def pi(self, state: Any) -> Any:
        """Return the policy corresponding to the current V_π(s)."""
        # Compute Q-value for each action
        # Note this is the only place where we use knowledge of the MDP
        q_values = {}  # action -> Q-value  @inspect q_values
        for action, successors in get_action_successors(self.mdp, state).items():
            q_values[action] = sum(succ.prob * (succ.reward + self.discount * self.V[succ.state]) for succ in successors)  # @inspect q_values

        # Take the action with the highest Q-value
        action = max(q_values.keys(), key=lambda action: q_values[action])  # @inspect action

        return action

    def incorporate_feedback(self, state: Any, action: Any, reward: Any, next_state: Any, is_end: bool) -> None:
        """Update V_π(s) based on the feedback (s, a, r, s')."""
        # Predicted
        predicted = self.V[state]  # @inspect predicted

        # Target
        target = reward + self.discount * self.V[next_state]  # @inspect target

        # Update
        self.V[state] += self.learning_rate * (target - predicted)  # @inspect self.V


def td_learning_for_games():
    text("TD 학습은 일반적인 MDP에도 적용할 수 있습니다.")
    text("이제 두 사람이 플레이하는 게임에 적용합니다.")
    text("- 다음 상태는 Succ(s, a)로 결정됩니다.")
    text("- 이 예에서는 게임이 끝나야 효용이 정해집니다.")
    text("- 참가자는 에이전트와 상대방 두 사람입니다.")

    text("에이전트와 상대가 같은 가치 함수 V_π(s)를 사용하는 **자기 대국**을 합니다.")
    text("에이전트는 값을 최대화하고 상대는 같은 값을 최소화합니다.")
    text("- π_agent(s) = argmax_a V_π(Succ(s, a))")
    text("- π_opp(s) = argmin_a V_π(Succ(s, a))")

    text("**백개먼**")
    text("각 참가자는 자신의 말을 이동시켜 보드 밖으로 모두 빼내려고 합니다.")
    image("images/backgammon1.jpg", width=300)
    text("한 번에 이동할 수 있는 칸 수는 주사위로 정합니다.")
    image("images/backgammon2.jpg", width=300)
    text("추가 규칙")
    text("- 상대 말이 하나만 있는 지점에 도착하면 그 말을 중앙의 바(bar)로 보냅니다.")
    text("- 상대 말이 둘 이상 놓인 지점에는 도착할 수 없습니다.")

    text("백개먼에서는 주사위 때문에 전이에 확률적 요소가 생깁니다.")
    text("주사위와 양측의 선택을 차례대로 실행해 대국을 진행합니다.")
    text("π_dice → π_agent → π_dice → π_opp → π_dice → π_agent → …")
    text("양측의 정책은 학습하지만 주사위의 확률 분포는 고정돼 있습니다.")

    text("매개변수가 있는 가치 함수를 정의합니다.")
    text("먼저 상태마다 특성 벡터 φ(s)를 정의합니다.")
    image("images/backgammon-features.png", width=400)
    text("선형 함수라면 V(s; w) = φ(s) · w로 계산합니다.")
    text("다층 퍼셉트론을 쓰면 V(s; w) = MLP_w(φ(s))로 계산합니다.")

    text("이 가치 함수를 TD 학습으로 갱신합니다.")


def historical_examples():
    text("### 체커")
    image("images/checkers.jpg", width=200)
    text("아서 새뮤얼의 체커 프로그램(1959)")
    text("- 자기 자신과 반복해서 대국하며 학습했습니다.")
    text("- 직접 설계한 특성, 선형 평가 함수, 중간 보상을 사용했습니다.")
    text("- 알파-베타 가지치기와 탐색 휴리스틱을 썼습니다.")
    text("- 아마추어 선수 수준에 도달했습니다.")
    text("- IBM 701에서 동작했고 강의에 제시된 메모리는 약 9K였습니다.")

    text("### 백개먼")
    image("images/backgammon1.jpg", width=200)
    text("제럴드 테서로의 TD-Gammon(1992)")
    text("- 약 100만 번의 자기 대국에서 가중치를 학습했습니다.")
    text("- 비교적 단순한 특성과 신경망을 사용했고 중간 보상은 주지 않았습니다.")
    text("- 전문가 수준에 도달했고 초반 수에 관한 새로운 분석을 제시했습니다.")

    text("### 바둑")
    image("images/go.jpg", width=200)
    text("AlphaGo Zero(2017)")
    text("- 자기 대국 약 490만 판으로 학습했습니다.")
    text("- 돌의 배치 같은 기본 특성, 신경망, 몬테카를로 트리 탐색을 사용했습니다. 중간 보상은 없었습니다.")
    text("- 2016년 이세돌에게 이긴 AlphaGo를 이겼습니다.")
    text("- 바둑의 수를 평가하는 새로운 관점을 제시했습니다.")


if __name__ == "__main__":
    main()