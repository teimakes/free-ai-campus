from edtrace import text, link, image, note
import numpy as np
import torch
from einops import einsum, reduce, rearrange
import timeit


def main():
    image("images/tensor.jpg", width=200), note("‘텐서’라는 말을 들을 때 어떤 대상을 떠올리는지 생각해 보세요.")
    text("**텐서**는 현대 기계학습에서 수치 데이터를 표현하는 기본 단위입니다.")
    text("데이터, 모델 매개변수, 기울기, 중간 계산 결과인 활성화값 등을 텐서로 나타냅니다.")
    text("텐서는 과학과 공학의 다른 분야에서도 쓰입니다.")
    text("NumPy 예제로 텐서의 성질과 연산을 살펴봅니다.")

    creating_tensors()
    tensor_examples()
    viewing_tensors()
    elementwise_operations()
    matrix_multiplication()
    efficiency()
    einops()

    text("정리")
    text("- 데이터와 계산에 필요한 값을 텐서로 표현합니다.")
    text("- 계산을 소수의 텐서 연산으로 표현하면 효율을 높일 수 있습니다.")
    text("- einops를 사용하면 각 축에 어떤 연산을 하는지 쉽게 읽을 수 있습니다.")
    text("- 직접 모양을 바꾸고 결과를 계산해 보세요.")


def creating_tensors():
    text("텐서는 벡터와 행렬을 일반화한 다차원 배열로 표현합니다.")

    text("가장 단순한 텐서는 축이 없는 **스칼라**, 즉 0차 텐서입니다.")
    x = np.array(42)  # @inspect x
    s = x.shape  # @inspect s

    text("**벡터**는 축이 하나인 1차 텐서입니다.")  # @clear x s
    x = np.array([1, 2, 3])  # @inspect x
    s = x.shape  # @inspect s

    text("**행렬**은 두 축을 갖는 2차 텐서입니다.")  # @clear x s
    x = np.array([  # @inspect x
        [1, 2, 3],
        [4, 5, 6],
    ])
    s = x.shape  # @inspect s

    text("일반적인 텐서에는 임의 개수의 축이 있을 수 있습니다. 다음은 3차 텐서입니다.")  # @clear x s
    x = np.array([  # @inspect x
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        [
            [7, 8, 9],
            [10, 11, 12],
        ],
    ])
    s = x.shape  # @inspect s

    text("다음과 같이 텐서의 일부 구간을 슬라이스로 꺼낼 수 있습니다.")  # @clear s
    y = x[1]  # @inspect y
    y = x[1][0]  # @inspect y
    y = x[1][0][2]  # @inspect y

    text("일반적으로 모든 값을 직접 적어 텐서를 만들지는 않습니다.")  # @clear x y

    text("규칙이 있는 텐서는 전용 함수로 만듭니다.")

    # Create a 2x3 array of zeros
    x = np.zeros((2, 3))  # @inspect x

    # Create a 2x3 array of ones
    x = np.ones((2, 3))  # @inspect x

    # Create a 2x3 array filled with random numbers from a normal distribution
    x = np.random.randn(2, 3)  # @inspect x

    # Create a 3x3 identity matrix
    x = np.eye(3)  # @inspect x

    # Create a matrix where the diagonal is a vector
    x = np.diag([1, 2, 3])  # @inspect x

    text("디스크에서 텐서를 읽거나 디스크에 저장할 수도 있습니다.")
    np.save("var/x.npy", x)
    new_x = np.load("var/x.npy")  # @inspect new_x


def tensor_examples():
    text("다음은 기계학습에서 자주 쓰는 텐서의 모양입니다.")

    # A D-dimensional data point
    D = 2  # Number of dimensions
    x = np.ones(D)  # @inspect x
    text("여기서 `np.ones`를 사용한 이유는 원하는 모양의 텐서를 쉽게 만들기 위해서입니다.")

    text("여러 표본을 한 번에 처리하도록 배치로 묶을 수 있습니다.")  # @clear x
    N = 3  # Number of examples
    # A dataset of N examples, each D-dimensional point
    x = np.ones((N, D))  # @inspect x

    text("언어 모델링에서 각 표본은 일정한 길이의 시퀀스입니다. 아래 축을 확인하세요.")  # @clear x
    L = 4  # Length of sequence
    # A dataset of N examples, each length L, each position is D-dimensional
    x = np.ones((N, L, D))  # @inspect x

    text("이미지 처리에서는 다음과 같이 축을 정합니다.")  # @clear x
    H = 2  # A height
    W = 2  # A width
    C = 3  # A number of channels (red, green, blue)
    x = np.ones((N, H, W, C))

    text("신경망의 가중치 행렬은 다음 두 차원 사이의 변환을 나타냅니다.")  # @clear x
    Din = 3  # ...a Din-dimensional input
    Dout = 2  # ...to a Dout-dimensional output
    w = np.ones((Din, Dout))  # @inspect w

    text("일반적으로 신경망의 매개변수는 여러 텐서로 이루어집니다.")
    text("DeepSeek-V3 모델의 매개변수를 예로 살펴보세요."), link("https://arxiv.org/abs/2412.19437")
    link("https://huggingface.co/deepseek-ai/DeepSeek-V3?show_file_info=model.safetensors.index.json", title="DeepSeek-V3 on Hugging Face")


def viewing_tensors():
    text("텐서에서 인덱스나 슬라이스로 일부를 꺼낼 수 있습니다.")
    x = np.random.randn(2, 3)  # @inspect x

    # Get row 0
    y = x[0]  # @inspect y

    # Get column 1
    y = x[:, 1]  # @inspect y

    # Transpose the matrix
    y = x.transpose(1, 0)  # @inspect y

    text("아래 연산들은 텐서 데이터를 복사하지 않습니다.")
    text("따라서 원래 텐서를 바꾸면 같은 데이터를 참조하는 뷰에도 변경이 반영됩니다.")
    text("x의 원소를 바꿨을 때 y에도 같은 변경이 나타나는지 확인하세요.")
    x[0][0] = 100  # @inspect x y
    text("공유되는 데이터를 의도하지 않게 바꾸지 않도록 필요한 경우에만 텐서를 직접 수정하세요.")


def elementwise_operations():
    text("원소별 연산은 텐서의 각 원소에 지정한 연산을 적용합니다.")
    text("결과로 같은 모양의 새 텐서를 반환합니다.")

    x = np.array([1, 4, 9])  # @inspect x
    y = np.power(x, 2)  # @inspect y
    y = np.sqrt(x)  # @inspect y

    y = x + x  # @inspect y
    y = x * 3  # @inspect y
    y = x / 2  # @inspect y

    text("`triu`는 행렬의 위쪽 삼각 부분을, `tril`은 아래쪽 삼각 부분을 취합니다.")  # @clear y
    x = np.ones((3, 3))  # @inspect x
    y = np.triu(x)  # @inspect y
    y = np.tril(x)  # @inspect y
    text("트랜스포머에서 입력의 일부 위치를 가리는 마스크를 만들 때 사용할 수 있습니다.")

    text("기존 텐서와 같은 모양을 유지한 채 0 또는 1로 채운 텐서도 만들 수 있습니다.")
    y = np.zeros_like(x)  # @inspect y
    y = np.ones_like(x)  # @inspect y


def matrix_multiplication():
    text("이제 딥러닝에서 자주 쓰는 행렬 곱셈을 살펴봅니다.")
    x = np.ones((4, 6))  # @inspect x
    w = np.ones((6, 3))  # @inspect w
    y = x @ w  # @inspect y
    assert y.shape == (4, 3)

    text("여러 행렬 곱셈을 배치로 묶어서 수행할 수 있습니다.")  # @clear y
    x = np.ones((2, 4, 6))  # @inspect x
    w = np.ones((6, 3))  # @inspect w
    y = x @ w  # @inspect y
    assert y.shape == (2, 4, 3)
    text("이 예에서는 x[0], x[1] 등 각 슬라이스에 같은 가중치 행렬 `w`를 곱합니다.")
    text("`w`가 x의 각 슬라이스에 브로드캐스트된다고 말합니다.")


def efficiency():
    text("같은 결과를 계산하는 방법은 여러 가지입니다.")
    text("가능하면 계산을 텐서 연산으로 표현하세요.")
    N = 16
    x = np.ones((N, N))
    w = np.ones((N, N))

    text("먼저 Python 반복문으로 행렬 곱을 계산해 봅시다.")
    def slow_matmul() -> np.ndarray:
        y = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    y[i, j] += x[i, k] * w[k, j]
        return y
    python_time = timeit.timeit(slow_matmul, number=1)  # @inspect slow_time @stepover

    text("이제 같은 계산을 NumPy로 수행하세요.")
    numpy_time = timeit.timeit(lambda: x @ w, number=1)  # @inspect fast_time @stepover

    # How much faster is NumPy than Python?
    speedup = python_time / numpy_time  # @inspect speedup

    text("행렬이 크면 GPU에서 행렬 곱을 더 빠르게 수행할 수 있습니다.")

def einops():
    einops_motivation()

    text("einops는 각 축에 이름을 붙여 텐서를 조작하는 라이브러리입니다.")
    text("아인슈타인의 합산 표기법(1916)에서 아이디어를 얻었습니다.")
    link(title="[Einops tutorial]", url="https://einops.rocks/1-einops-basics/")

    einops_einsum()
    einops_reduce()
    einops_rearrange()
    

def einops_motivation():
    text("기존 PyTorch 표기 예입니다.")
    x = torch.ones(2, 2, 3)      # batch seq hidden  @inspect x
    y = torch.ones(2, 2, 3)      # batch seq hidden  @inspect y
    z = x @ y.transpose(-2, -1)  # batch seq seq  @inspect z
    text("축 번호 −2와 −1이 어떤 의미인지 혼동하기 쉽습니다.")


def einops_einsum():
    text("einsum은 축 이름으로 곱할 원소와 합산할 축을 지정하는 일반화된 행렬 곱입니다.")

    x = torch.ones(3, 4)  # seq1 hidden @inspect x
    y = torch.ones(4, 3)  # hidden seq2 @inspect y

    # Old way
    z = x @ y   # seq1 seq2  @inspect z

    # New (einops) way
    z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")  # @inspect z

    text("축의 수가 더 많은 예를 살펴봅시다.")  # @clear x y z

    x = torch.ones(2, 3, 4)  # batch seq1 hidden @inspect x
    y = torch.ones(2, 3, 4)  # batch seq2 hidden @inspect y

    # Old way
    z = x @ y.transpose(-2, -1)  # batch seq1 seq2  @inspect z

    # New (einops) way
    z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z
    text("출력에 이름을 남기지 않은 축에 대해서는 합을 구합니다.")

    text("`...`로 임의 개수의 축에 대한 브로드캐스팅도 표현할 수 있습니다.")
    z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z


def einops_reduce():
    text("하나의 텐서에서 지정한 축에 대해 합, 평균, 최댓값, 최솟값 등을 구할 수 있습니다.")
    x = torch.ones(2, 3, 4)  # batch seq hidden @inspect x

    # Old way
    y = x.sum(dim=-1)  # @inspect y

    # New (einops) way
    y = reduce(x, "... hidden -> ...", "sum")  # @inspect y


def einops_rearrange():
    text("때로 한 축의 길이는 두 차원을 합쳐 펼친 결과입니다.")
    text("이 경우 두 차원 중 하나에만 연산을 적용하고 싶을 수 있습니다.")

    x = torch.ones(3, 8)  # seq total_hidden @inspect x
    text("여기서 `total_hidden`은 `heads * hidden1`을 하나의 축으로 펼친 것입니다.")
    w = torch.ones(4, 4)  # hidden1 hidden2 @inspect w

    text("`total_hidden`을 `heads`와 `hidden1`의 두 축으로 나눕니다.")
    x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # @inspect x

    text("가중치 `w`로 변환합니다.")
    x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")  # @inspect x

    text("마지막으로 `heads`와 `hidden2`를 다시 하나의 축으로 합칩니다.")
    x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")  # @inspect x


if __name__ == "__main__":
    main()
