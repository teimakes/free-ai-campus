import numpy as np
from dataclasses import dataclass
from edtrace import text, link, plot
from altair import Chart, Data


def main():
    text("지난 단원에서는 텐서와 역전파를 다뤘습니다.")
    text("이번 단원에서는 **선형 회귀**를 예로 기계학습의 전체 과정을 살펴봅니다.")

    prediction_task()
    machine_learning_problem()

    hypothesis_class()
    loss_function()
    optimization_algorithm()

    text("정리")
    text("- 예측기는 입력을 받아 출력을 계산합니다.")
    text("- 학습 데이터는 (입력, 출력) 쌍의 집합입니다.")
    text("- 학습 알고리즘은 학습 데이터로부터 예측기를 구합니다.")
    text("- 가설 공간은 선택할 수 있는 모든 예측기의 집합입니다.")
    text("- 손실 함수는 주어진 매개변수의 예측기가 데이터에 얼마나 잘 맞는지 오차로 나타냅니다.")
    text("- 최적화 알고리즘은 손실을 최소화하는 매개변수를 구합니다.")
    text("- 경사 하강법은 기울기의 반대 방향으로 매개변수를 반복해서 갱신합니다.")

    
def prediction_task():
    text("공부한 시간을 이용해 시험 점수를 예측하는 문제를 생각해 보세요.")
    text("- **입력**: 공부한 시간(예: 3시간)")
    text("- **출력**: 시험 점수(예: 70점)")

    text("**예측기**는 입력을 받아 출력을 내는 함수입니다.")
    text("다음은 예측기 하나의 예입니다.")
    def fixed_f(x: float) -> float:  # @inspect x
        y = 2 * x + 1  # @inspect y
        return y

    text("입력 `x`를 예측기에 넣으면 출력 `y`를 얻습니다.")
    x1 = 1.0  # Input  @inspect x1
    y1 = fixed_f(x1)  # Output  @inspect y1
    x2 = 2.0  # Input  @inspect x2  @clear x1 y1
    y2 = fixed_f(x2)  # Output  @inspect y2

    text("여러 입력값에서 예측값을 계산하여 그래프로 나타낼 수 있습니다.") # @clear x2 y2
    values = [{"x": x, "y": fixed_f(x)} for x in np.linspace(0.0, 5.0, 30)]  # @stepover @inspect values
    plot(Chart(Data(values=values)).mark_line().encode(x="x:Q", y="y:Q").to_dict())  # @clear values

    text("이러한 예측기는 어떻게 구할까요?")


def machine_learning_problem():
    text("기계학습은 원하는 입력과 출력의 관계를 예로 보여 주는 학습 데이터에서 시작합니다.")
    text("**학습 데이터**는 여러 표본의 집합입니다.")
    text("각 **표본**은 (입력, 출력) 쌍입니다.")
    training_data = get_training_data()  # @inspect training_data

    text("**학습 알고리즘**은 학습 데이터를 받아 예측기를 구합니다.")

    text("다음 세 가지를 정해야 합니다.")
    text("1. 어떤 예측기들을 선택할 수 있습니까? **가설 공간**을 정합니다.")
    text("2. 예측기가 얼마나 좋은지 어떻게 측정합니까? **손실 함수**를 정합니다.")
    text("3. 가장 좋은 예측기를 어떻게 구합니까? **최적화 알고리즘**을 정합니다.")


@dataclass(frozen=True)
class Example1D:
    input: float
    output: float


def get_training_data():
    return [
        Example1D(input=1, output=4),
        Example1D(input=2, output=6),
        Example1D(input=4, output=7),
    ]


def hypothesis_class():
    text("어떤 예측기들을 선택할 수 있을까요?")

    text("앞에서는 예측기 하나만 살펴봤습니다.")
    def fixed_f(x: float) -> float:
        return 2 * x + 1

    text("이번에는 선택 가능한 예측기의 **집합**을 정의합니다.")
    text("학습 알고리즘이 이 집합에서 가장 적합한 예측기를 고를 수 있습니다.")
    text("예측기 집합을 정의하려면 먼저 **매개변수**를 정합니다.")

    text("선형 예측기의 매개변수는 **가중치 벡터**와 **편향**으로 구성됩니다.")
    params = Parameters1D(weight=3, bias=1)

    text("매개변수 값이 주어지면 다음과 같이 예측기를 정의합니다.")
    def f(params: Parameters1D, x: float) -> float:  # @inspect params x
        """Applies the linear predictor given by `params` to input `x`."""
        y = params.weight * x + params.bias  # @inspect y
        return y

    text("입력 하나를 예측기에 넣어 보세요.")
    x1 = 1  #  @inspect x1
    y1 = f(params, x1)  # @inspect y1

    text("다른 매개변수를 넣으면 다른 예측기를 얻습니다.")  # @clear params x1 y1
    params = Parameters1D(weight=2, bias=0.2)
    x1 = 1  #  @inspect x1
    y1 = f(params, x1)  # @inspect y1

    text("**가설 공간**은 가중치와 편향을 달리해 만들 수 있는 모든 예측기의 집합입니다.")

    text("딥러닝에서는 다음과 같이 대응됩니다.")
    text("- **모델 구조**가 가설 공간을 정합니다.")
    text("- 특정 매개변수로 정한 **모델**이 예측기입니다.")

    text("일반적으로 모델의 매개변수는 여러 텐서로 구성됩니다.")
    text("다음은 DeepSeek-V3 모델의 매개변수입니다."), link("https://arxiv.org/abs/2412.19437")
    link("https://huggingface.co/deepseek-ai/DeepSeek-V3?show_file_info=model.safetensors.index.json", title="DeepSeek-V3 on Hugging Face")


@dataclass(frozen=True)
class Parameters1D:
    weight: float
    bias: float


def loss_function():
    text("이제 가능한 예측기 각각을 어떻게 평가할지 정해야 합니다.")

    text("예측기 하나를 골라 봅시다.")
    params = Parameters1D(weight=2, bias=1)  # @inspect params

    values = [{"x": x, "y": f(params, x)} for x in np.linspace(0.0, 5.0, 30)]  # @stepover @inspect values
    plot(Chart(Data(values=values)).mark_line().encode(x="x:Q", y="y:Q").to_dict())  # @clear values

    text("앞서 정의한 학습 데이터를 다시 살펴보세요.")
    training_data = get_training_data()  # @inspect training_data @stepover
    
    text("매개변수 `params`는 `training_data`에 얼마나 잘 맞습니까?")
    text("손실 함수는 주어진 매개변수로 표본 하나를 예측했을 때의 오차를 측정합니다.")
    loss = compute_loss(params, training_data[0])  # @inspect loss

    text("학습 손실은 모든 학습 표본에서 구한 손실의 평균입니다.")  # @clear loss
    train_loss = compute_train_loss(params, training_data)  # @inspect train_loss

    text("다른 매개변수를 넣으면 다른 예측기를 얻습니다.")
    params2 = Parameters1D(weight=1, bias=1)  # @inspect params2
    train_loss2 = compute_train_loss(params2, training_data)  # @inspect train_loss2 @stepover
    text("이 예측기는 앞의 예측기보다 학습 손실이 크므로 이 기준에서는 성능이 더 낮습니다.")
    

def f(params: Parameters1D, x: float) -> float:  # @inspect params x
    """Applies the linear predictor given by `params` to input `x`."""
    y = params.weight * x + params.bias  # @inspect y
    return y


def compute_loss(params: Parameters1D, example: Example1D) -> float:  # @inspect params example
    """Computes the loss of the linear predictor given by `params` on example `example`."""
    residual = f(params, example.input) - example.output  # @inspect residual
    loss = residual ** 2  # @inspect loss
    return loss


def compute_grad_loss(params: Parameters1D, example: Example1D) -> np.ndarray:
    """Computes the gradient of the loss of the linear predictor given by `params` on `example`."""
    residual = (params.weight * example.input + params.bias) - example.output  # @inspect residual
    loss = residual ** 2  # @inspect loss
    # grad[0] = d loss / d weight
    # grad[1] = d loss / d bias
    grad = 2 * residual * np.array([example.input, 1])  # @inspect grad
    return grad


def compute_train_loss(params: Parameters1D, training_data: list[Example1D]) -> float:  # @inspect params training_data
    """Computes the training loss of the linear predictor given by `params` on the `training_data`."""
    losses = [compute_loss(params, example) for example in training_data]  # @inspect losses @stepover
    train_loss = np.mean(losses)  # @inspect train_loss
    return train_loss


def compute_gradient_train_loss(params: Parameters1D, training_data: list[Example1D]) -> np.ndarray:  # @inspect params training_data
    """Computes the gradient of the training loss of the linear predictor given by `params` on the `training_data`."""
    grads = [compute_grad_loss(params, example) for example in training_data]  # @inspect grads  @stepover
    grad = np.mean(grads, axis=0)  # @inspect grad
    return grad


def optimization_algorithm():
    text("각 매개변수 집합 `params`에 대해 학습 손실 `train_loss`를 계산할 수 있습니다.")

    params = Parameters1D(weight=0, bias=1)  # @inspect params
    training_data = get_training_data()  # @inspect training_data @stepover
    train_loss = compute_train_loss(params, training_data)  # @inspect train_loss

    text("목표는 학습 손실을 가장 작게 하는 매개변수를 찾는 것입니다.")
    text("이를 최적화 문제라고 합니다.")
    text("처음에는 어떤 방향으로 매개변수를 바꿔야 할지 알기 어렵습니다.")

    text("기울기는 함수값이 가장 빠르게 증가하는 방향을 가리킵니다.")
    text("손실을 줄이려면 기울기의 반대 방향으로 이동합니다.")

    text("먼저 기울기를 계산합니다.")
    grad = compute_gradient_train_loss(params, training_data)  # @inspect grad

    text("그다음 기울기의 반대 방향으로 조금 이동합니다.")
    learning_rate = 0.01
    params = Parameters1D(  # @inspect params
        weight=params.weight - learning_rate * grad[0],
        bias=params.bias - learning_rate * grad[1],
    )

    text("갱신한 매개변수에서 학습 손실을 다시 계산해 보세요.")
    new_train_loss = compute_train_loss(params, training_data)  # @inspect new_train_loss @stepover
    text("이전보다 손실이 줄었습니다.")

    text("이 갱신을 반복하는 방법이 경사 하강법입니다.")
    gradient_descent()

    text("추가로 살펴볼 점")
    text("- 학습률은 한 번에 이동하는 거리를 정합니다. 수렴 속도와 안정성에 영향을 줍니다.")
    text("- 볼록 함수에서는 적절한 조건 아래 수렴을 보장할 수 있습니다. 일반적인 심층 신경망에서는 같은 보장을 하기 어렵습니다.")
    text("- 다른 최적화 알고리즘으로 확률적 경사 하강법과 Adam이 있습니다.")


def gradient_descent():
    training_data = get_training_data()  # @stepover
    params = Parameters1D(weight=0, bias=1)  # @inspect params
    learning_rate = 0.01
    for step in range(10):  # @inspect step
        train_loss = compute_train_loss(params, training_data)  # @inspect train_loss @stepover
        grad = compute_gradient_train_loss(params, training_data)  # @inspect grad @stepover
        params = Parameters1D(  # @inspect params
            weight=params.weight - learning_rate * grad[0],
            bias=params.bias - learning_rate * grad[1],
        )


if __name__ == "__main__":
    main()
