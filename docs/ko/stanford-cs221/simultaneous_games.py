from edtrace import text, image, link
from sympy import symbols

def main():
    text("지금까지는 두 사람이 번갈아 행동하는 게임을 다뤘습니다.")
    text("이번에는 두 사람이 동시에 행동하는 게임을 봅니다.")
    link("https://stanford-cs221.github.io/autumn2023/modules/module.html#include=games/simultaneous-games.js&mode=print6pp", title="[Autumn 2023 lecture]")

    text("예를 들어 가위바위보가 있습니다.")
    image("images/rock-paper-scissors.jpg", width=200)

    text("내 전략을 상대에게 공개해도 여전히 최적으로 플레이할 수 있을까요?")

    text("차례가 있는 게임에서는 게임 트리로 미니맥스 정책을 계산했습니다.")
    image("images/minimax.png", width=400)

    text("동시 게임에서 두 사람은 상대가 이번에 선택한 행동을 보지 못하고 움직입니다.")
    text("상대의 수를 먼저 본 뒤 반응하는 트리로는 이 조건을 그대로 표현할 수 없습니다.")

    zero_sum_games()
    non_zero_sum_games()

    text("정리")
    text("- 동시 게임에서는 두 사람이 동시에 행동을 선택합니다.")
    text("- 상대가 전략을 먼저 정해 공개하면 나중에 대응하는 사람은 순수 전략으로도 최선의 대응을 할 수 있습니다.")
    text("- 미니맥스 정리에 따르면 유한한 2인 제로섬 게임에서 혼합 전략을 허용할 때 두 사람 모두 최적 전략을 사용할 수 있습니다.")
    text("- 유한한 비제로섬 게임에도 내시 균형이 존재하며, 여러 개일 수 있습니다.")
    text("- 이러한 문제를 게임 이론과 경제학에서 연구합니다.")


def zero_sum_games():
    text("먼저 두 사람이 동시에 행동하는 제로섬 게임을 살펴봅니다.")
    zero_sum_games_definitions()  # Problem
    minimax_theorem()             # Solution

def zero_sum_games_definitions():
    text("다음 게임을 예로 들어 봅시다.")
    image("images/two-finger-morra.png", width=400)
    text("A는 B와 같은 수의 손가락을 내는 편이 유리하고, 합이 4일 때 얻는 보상이 더 큽니다.")

    text("**한 번에 끝나는 동시 게임**")
    text("참가자는 A와 B 두 명입니다.")
    text("행동 쌍 (a, b)마다 보수 행렬의 값 V(a, b)가 주어집니다.")
    text("제로섬이면 A의 효용은 V(a, b), B의 효용은 −V(a, b)입니다.")
    text("이 예제는 상태 전이가 없으며 각 참가자가 행동을 한 번만 선택합니다.")

    image("images/morra-payoff.png", width=400)
    actions = [1, 2]
    V = {
        1: {1: 2, 2: -3},
        2: {1: -3, 2: 4},
    }

    text("**전략** 또는 정책의 정의")
    text("**순수 전략**은 하나의 행동 a를 확정적으로 고릅니다.")
    text("**혼합 전략**은 행동들에 대한 확률 분포 π(a)를 정합니다.")

    text("손가락을 하나 또는 둘 내는 모라 게임의 정책 예")
    always_one = {1: 1.0}  # π = [1, 0]
    always_two = {2: 1.0}  # π = [0, 1]
    uniform = {1: 0.5, 2: 0.5}  # π = [0.5, 0.5]

    text("두 정책의 기대 보수")
    text("V(π_A, π_B) = Σ_a Σ_b π_A(a) π_B(b) V(a, b)")
    value = evaluate_game(V, uniform, uniform)  # @inspect value
    value = evaluate_game(V, always_one, uniform)  # @inspect value @stepover
    value = evaluate_game(V, always_two, uniform)  # @inspect value @stepover
    value = evaluate_game(V, uniform, always_one)  # @inspect value @stepover
    value = evaluate_game(V, uniform, always_two)  # @inspect value @stepover


def evaluate_game(V, policy_a, policy_b):  # @inspect V policy_a policy_b
    """Computed expected utility of the game."""
    value = 0
    for a, prob_a in policy_a.items():
        for b, prob_b in policy_b.items():
            value += prob_a * prob_b * V[a][b]
    return value


def minimax_theorem():
    text("최적 전략을 어떻게 구할까요?")
    text("전략을 하나 정한 뒤 짝과 함께 시험해 봅니다.")

    text("두 정책을 사용했을 때의 게임 값 V(π_A, π_B)")
    text("A는 이 값을 최대화하려 하고")
    text("B는 같은 값을 최소화하려 합니다.")
    text("두 사람이 **동시에** 선택해야 합니다.")
    image("images/deadlock-traffic.png", width=150)

    text("비교를 위해 한 사람이 먼저 전략을 공개하는 경우부터 생각합니다.")

    text("먼저 순수 전략, 즉 하나의 행동을 정하는 경우입니다.")
    image("images/pure-a-b.png", width=400)
    image("images/second-is-no-worse.png", width=400)

    text("다음으로 혼합 전략을 생각합니다.")
    text("A가 혼합 전략 π_A를 사용한다고 가정합니다.")
    pi_A = {1: 0.5, 2: 0.5}  # π_A = [0.5, 0.5]

    text("이때 B의 최선 대응을 계산합니다.")
    text("V(π_A, π_B) = π_A(1) π_B(1) V(1, 1) + π_A(1) π_B(2) V(1, 2) + π_A(2) π_B(1) V(2, 1) + π_A(2) π_B(2) V(2, 2)")
    text("V(π_A, π_B) = 0.5 * π_B(1) (2 - 3) + 0.5 * π_B(2) (4 - 3)")
    text("V(π_A, π_B) = -0.5 * π_B(1) + 0.5 * π_B(2)")
    text("B의 최적 정책은 π_B(1) = 1, π_B(2) = 0입니다.")

    text("상대 전략이 고정되면 두 번째 참가자는 항상 순수 전략 중 하나를 최선 대응으로 고를 수 있습니다.")
    image("images/second-pure.png", width=500)
    
    text("일반적으로 A의 전략을 π_A = [p, 1−p]로 씁니다.")
    image("images/mixed-a-b.png", width=400)
    text("이 순서에서 얻는 게임 값")
    image("images/mixed-a-b-value.png", width=400)

    text("이번에는 B가 혼합 전략 π_B = [p, 1−p]를 먼저 정하도록 합니다.")
    image("images/mixed-b-a.png", width=400)
    text("순서를 바꿨을 때의 게임 값")
    image("images/mixed-b-a-value.png", width=400)

    text("두 값이 일치하는 이유가 있습니다.")
    image("images/minimax-theorem.png", width=600)
    text("이는 선형계획법의 쌍대성으로 증명할 수 있습니다.")
    text("선형계획법으로 최적 혼합 전략을 계산할 수 있습니다.")

    text("**최적 혼합 전략의 확률 분포를 공개해도 보장받는 게임 값은 줄지 않습니다.** 실제로 표집한 이번 행동까지 알려 주는 경우와 구분합니다.")

    text("두 손가락 모라의 경우")
    text("- A의 최적 혼합 전략은 [7/12, 5/12]입니다.")
    text("- B의 최적 혼합 전략도 [7/12, 5/12]입니다.")

    V = {
        1: {1: 2, 2: -3},
        2: {1: -3, 2: 4},
    }
    pi_opt = {1: 7/12, 2: 5/12}
    value = evaluate_game(V, pi_opt, pi_opt)  # @inspect value @stepover

    text("서로 최적으로 플레이하는 상태에서 미니맥스 원리를 적용하면 다음과 같습니다.")
    text("- 상대만 전략을 바꾸면 내 기대 보수는 같거나 커집니다.")
    text("- 나만 전략을 바꾸면 내 기대 보수는 같거나 작아집니다.")


def non_zero_sum_games():
    non_zero_sum_games_definitions()  # Problem
    nash_equilibria()                 # Solution


def non_zero_sum_games_definitions():
    text("지금까지는 A와 B의 효용을 더하면 0인 제로섬 게임이었습니다.")
    text("이제 각자의 효용을 독립적으로 정할 수 있는 비제로섬 게임을 봅니다.")
    link("https://stanford-cs221.github.io/autumn2023/modules/module.html#include=games%2Fnon-zero-sum-games.js&mode=print6pp", title="[Autumn 2023 lecture]")

    text("참가자들의 효용이 어떤 관계인지 비교합니다.")
    text("- 두 사람의 제로섬 경쟁에서는 선형계획법이나 게임 트리 탐색으로 미니맥스 해를 구합니다.")
    text("- 모두의 효용이 같은 협력 게임에서는 탐색으로 공동의 효용을 최대화할 수 있습니다.")
    text("- 현실에는 경쟁과 협력이 함께 있는 경우가 많습니다.")

    image("images/prisoners-dilemma.png", width=500)

    text("**참가자별 보수 행렬**")
    text("V_p(π_A, π_B)는 A와 B가 각각 π_A와 π_B를 쓸 때 참가자 p ∈ {A, B}의 기대 효용입니다.")

    text("이 예제의 효용은 수감 연수에 음의 부호를 붙인 값입니다.")
    image("images/payoff-prisoners.png", width=500)


def nash_equilibria():
    text("죄수의 딜레마는 제로섬이 아니므로 폰 노이만의 미니맥스 정리를 그대로 적용할 수 없습니다.")

    text("대신 한 사람만 전략을 바꿔서 이익을 볼 수 없는 상태인 내시 균형을 찾습니다.")
    image("images/nash-equilibrium.png", width=500)
    text("내시의 존재 정리(1950)")
    text("- 참가자 수가 유한하고 각 참가자에게 가능한 행동 수도 유한하다고 가정합니다.")
    text("- 혼합 전략을 허용하면 내시 균형이 **적어도 하나** 존재합니다.")

    text("내시 균형의 예")
    image("images/payoff-morra.png", width=500)
    text("이 제로섬 모라 게임에서는 두 사람 모두 [7/12, 5/12]를 사용하는 내시 균형이 미니맥스 해이기도 합니다.")
    
    image("images/payoff-collaborative-morra.png", width=500)
    text("이 협력 게임에서는 두 사람이 모두 1을 내거나 모두 2를 내는 경우가 각각 내시 균형입니다.")

    image("images/payoff-prisoners.png", width=500)
    text("이 죄수의 딜레마에서는 두 사람이 모두 증언하는 것이 내시 균형입니다.")

    text("동시 제로섬 게임")
    text("- 폰 노이만의 미니맥스 정리를 적용합니다.")
    text("- 최적 전략은 여러 개여도 게임 값은 하나입니다.")
    text("동시 비제로섬 게임")
    text("- 내시의 존재 정리를 적용할 수 있습니다.")
    text("- 균형이 여러 개일 수 있고 균형마다 참가자의 보수가 다를 수 있습니다.")

    text("정리")
    text("- 내시 균형에서 누구도 혼자 전략을 바꿔 이득을 볼 수 없습니다. 이것이 모든 참가자에게 가장 좋은 결과라는 뜻은 아닙니다.")
    text("- 유한한 비제로섬 게임에는 혼합 전략을 포함해 적어도 하나의 내시 균형이 있습니다.")


if __name__ == "__main__":
    main()