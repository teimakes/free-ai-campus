from edtrace import text, link, plot, note, image
from dataclasses import dataclass
import numpy as np
from altair import Chart, Data
from einops import einsum
from graphviz import Digraph


def main():
    text("지난 단원에서는 **텐서**를 다뤘습니다.")
    text("- 현대 기계학습에서는 데이터와 매개변수 등을 텐서로 표현합니다.")
    text("- einops를 사용하면 각 축의 의미가 계산식에 드러납니다.")
    einops_review()

    text("이번 단원에서는 **기울기(gradient)**를 다룹니다.")
    text("- 텐서 연산을 조합해 목적 함수를 정의합니다.")
    text("- 목적 함수의 기울기를 구하면 함숫값을 줄이려면 입력을 어느 방향으로 바꿔야 하는지 알 수 있습니다.")
    text("- 계산 그래프를 사용하면 기울기를 효율적으로 구할 수 있습니다.")

    motivation()
    gradients()
    computation_graphs()

    text("단원 정리")
    text("- einsum에서는 입력 축의 인덱스 조합마다 해당 원소를 곱해서 대응하는 출력 원소에 더합니다.")
    text("- 계산 그래프로 여러 연산을 연결해 새 텐서를 만듭니다. 이후에는 einsum도 사용합니다.")
    text("- 기울기와 편미분으로 입력 변화에 따른 함숫값의 변화율을 나타냅니다.")
    text("- 역전파는 계산 그래프에서 기울기를 구하는 일반적인 알고리즘입니다.")


def einops_review():
    text("텐서의 **차수(order)**는 축의 개수입니다. rank라고도 부르지만 행렬의 계수(rank)와 혼동할 수 있습니다.")
    text("- 0차 텐서는 스칼라입니다.")
    text("- 1차 텐서는 벡터입니다.")
    text("- 2차 텐서는 행렬입니다.")

    text("텐서의 **축(axis)** 개수는 텐서의 차수와 같습니다.")
    text("2차 텐서인 행렬에서 각 축은 다음과 같습니다.")
    text("- 0번 축은 행에 해당합니다.")
    text("- 1번 축은 열에 해당합니다.")

    text("einops에서는 텐서의 각 축에 이름을 붙입니다.")
    text("- 코드의 변수명을 정하듯이 축이 나타내는 대상에 따라 이름을 정합니다.")
    text("- 예를 들어 각 행이 데이터 한 건인 행렬에서는 축 이름을 example과 feature로 정할 수 있습니다.")
    text("- einsum 한 함수로 다양한 연산을 표현할 수 있습니다.")

    text("간단한 예로 einsum의 동작을 살펴봅시다.")

    text("먼저 벡터 연산을 살펴봅니다.")
    x = np.array([0, 1, 10])  # @inspect x

    # Identity: y[i] += x[i] for all i
    y = einsum(x, "i -> i")  # @inspect y

    # Sum: y += x[i] for all i
    y = einsum(x, "i ->")  # @inspect y

    # Elementwise product: y[i] += x[i] * x[i] for all i
    y = einsum(x, x, "i, i -> i")  # @inspect y

    # Dot product: y += x[i] * x[i] for all i
    y = einsum(x, x, "i, i ->")  # @inspect y

    # Outer product: y[i][j] += x[i] * x[j] for all i, j
    y = einsum(x, x, "i, j -> i j")  # @inspect y

    # Triple elementwise product: y[i] = x[i] * x[i] * x[i] for all i
    y = einsum(x, x, x, "i, i, i -> i")  # @inspect y

    # Triple outer product: y[i][j][k] += x[i] * x[j] * x[k] for all i, j, k
    y = einsum(x, x, x, "i, j, k -> i j k")  # @inspect y

    text("이어서 행렬 연산을 살펴봅니다.")  # @clear y
    m = np.array([[0, 1, 2], [1, 10, 0]])  # @inspect m

    # Sum of all entries: y += m[i][j] for all i, j
    y = einsum(m, "i j ->")  # @inspect y

    # Row sums: y[i] += m[i][j] for all i, j
    y = einsum(m, "i j -> i")  # @inspect y

    # Column sums: y[j] += m[i][j] for all i, j
    y = einsum(m, "i j -> j")  # @inspect y

    # Transpose: y[j][i] += m[i][j] for all i, j
    y = einsum(m, "i j -> j i")  # @inspect y

    # Matrix vector product: y[i] += m[i][j] * x[j] for all i, j
    y = einsum(m, x, "i j, j -> i")  # @inspect y

    # Matrix-matrix product m m^T: y[i][j] += m[i][k] * m[j][k] for all i, j, k
    y = einsum(m, m, "i k, j k -> i j")  # @inspect y

    # Matrix-matrix product m^T m: y[i][j] += m[k][i] * m[k][j] for all i, j, k
    y = einsum(m, m, "k i, k j -> i j")  # @inspect y

    text("einsum의 입력과 출력을 다음과 같이 정합니다.")
    text("- 입력은 축에 이름을 붙인 텐서들의 목록입니다. 여러 텐서에 같은 이름의 축이 나타날 수 있습니다.")
    text("- 출력은 텐서 하나입니다. 출력 축은 입력 축 중에서 선택합니다.")
    text("입력 축의 인덱스를 하나씩 정합니다. 예를 들어 (i, j, k) = (0, 2, 1)로 정한 경우입니다.")
    text("- 각 입력 텐서에서 이 인덱스에 해당하는 원소를 찾아 곱합니다. 예를 들면 m[k][i] * m[k][j]입니다.")
    text("- 그 값을 대응하는 출력 원소에 더합니다. 예를 들면 y[i][j]에 더합니다.")

    text("모든 인덱스 조합에 대해 이 곱셈과 덧셈을 반복합니다.")


def motivation():
    text("선형 회귀를 예로 살펴봅시다.")
    text("여기서는 기계학습 알고리즘보다 각 단계에서 텐서의 모양과 값이 어떻게 변하는지 살펴봅니다.")

    x = np.array([[1, 2, 0], [0, -1, 1]])  # n x d matrix @inspect x
    y = np.array([0, 3])  # n vector of targets @inspect y
    w = np.array([1, 0, 1])  # d vector of weights @inspect w

    text("기존 텐서에 여러 연산을 적용해 새로운 텐서를 만들 수 있습니다.")
    predictions = x @ w   # multiplication -> n vector of predictions @inspect predictions
    residuals = predictions - y   # elementwise subtraction -> n vector of residuals @inspect residuals
    losses = residuals ** 2  # elementwise power @inspect losses
    total_loss = np.sum(losses)  # sum all elements @inspect total_loss

    text("벡터를 입력받아 스칼라를 반환하는 **목적 함수**를 정의합니다.") # @clear predictions residuals losses total_loss w
    def objective(w: np.ndarray) -> float:
        loss = np.sum((x @ w - y) ** 2)  # @inspect loss
        return loss
    text("각각의 `w`에 대해 목적 함숫값을 계산할 수 있습니다.")
    loss = objective(np.array([1, 0, 1]))  # @inspect loss @stepover
    loss = objective(np.array([1, 0, -1]))  # @inspect loss @stepover
    
    text("목표는 `objective(w)`를 최소화하는 `w`를 찾는 것입니다.")
    text("현재의 `w`가 주어졌을 때, `objective(w)`를 줄이려면 `w`를 어떻게 조정해야 할까요?")
    

def gradients():
    text("다변수 미적분에서 배운 내용을 떠올려 봅시다.")
    text("함수의 **기울기**는 함숫값이 가장 빠르게 증가하는 방향을 가리킵니다. 가장 빠르게 감소하는 방향은 그 반대입니다.")

    text("기울기는 다음과 같은 문제에 사용합니다.")
    text("- 딥러닝 모델의 매개변수 최적화")
    text("- 모델의 오류를 최대화하는 입력 이미지 찾기(적대적 예제)")
    text("- 여러 데이터셋을 섞어 학습할 때 각 데이터셋의 비율 최적화")

    example_1d()
    example_2d()
    example_vector()

    text("단원 정리")
    text("- 입력이 텐서이고 출력이 스칼라인 함수를 생각해 봅시다.")
    text("- 편미분은 텐서의 한 원소만 바꿀 때 함숫값이 얼마나 변하는지 나타내는 변화율입니다.")
    text("- 모든 편미분을 입력과 같은 모양의 텐서로 모으면 기울기가 됩니다.")


def example_1d():
    text("간단한 스칼라 함수를 생각해 봅시다.")
    def f(x: float) -> float:  # @inspect x
        return x ** 2

    text("여러 입력값에 대한 함숫값을 계산해 그래프를 그립니다.")
    values = [{"x": x, "y": f(x)} for x in np.linspace(-2, 2, 30)]  # @stepover @inspect values
    plot(Chart(Data(values=values)).mark_line().encode(x="x:Q", y="y:Q").to_dict())  # @clear values

    text("`x`를 조금 바꾸면 `f(x)`는 얼마나 변할까요?")
    dx = 1e-4
    x = 1
    y = f(x)  # @inspect y
    new_y = f(x + dx)  # @inspect new_y
    text("입력 변화량 dx에 대응하는 출력 변화량 dy를 구합니다.")
    dy = (new_y - y) / dx  # @inspect dy

    text("dx가 0으로 갈 때 dy/dx의 극한이 **도함숫값**입니다. 다음과 같이 식으로도 구할 수 있습니다.")
    def df(x: float) -> float:
        return 2 * x  # @inspect df
    dy = df(x)  # @inspect dy @stepover

    text("그래프에서 도함숫값은 `x`에서 그은 접선의 기울기입니다.")


def example_2d():
    text("두 스칼라를 입력받아 스칼라를 출력하는 함수를 생각해 봅시다.")
    def f(x1: float, x2: float) -> float:
        return (x1 + x2) ** 2   # @inspect f
    y = f(1, 2)  # @inspect y

    text("각 입력에 대한 **편미분**을 식으로 구합니다.")
    def df_dx1(x1: float, x2: float) -> float:
        return 2 * (x1 + x2) * 1
    def df_dx2(x1: float, x2: float) -> float:
        return 2 * (x1 + x2) * 1

    dy_x1 = df_dx1(1, 2)  # @inspect dy_x1
    dy_x2 = df_dx2(1, 2)  # @inspect dy_x2

    text("(1, 2)에서 (dy_x1, dy_x2) 방향으로 움직이면 f가 가장 빠르게 증가합니다.")
    text("(1, 2)에서 -(dy_x1, dy_x2) 방향으로 움직이면 f가 가장 빠르게 감소합니다.")


def example_vector():
    text("이제 벡터를 입력으로 받는 함수를 살펴봅시다.")
    def f(x: np.ndarray):
        return np.sum(x) ** 2
    
    text("2차원 벡터를 입력받아 스칼라를 출력합니다.")
    y = f(np.array([1, 2]))  # @inspect y @stepover

    text("입력의 각 성분에 대해 편미분을 하나씩 구합니다.")
    text("- df/dx[0]은 x[0]만 바꿀 때 f의 변화율입니다.")
    text("- df/dx[1]은 x[1]만 바꿀 때 f의 변화율입니다.")
    
    text("각 성분에 대한 편미분을 벡터로 모은 것이 **기울기**입니다.")
    text("- ∇f = (df/dx[0], df/dx[1])")

    text("다음과 같이 기울기를 식으로 구해 봅시다.")
    def df(x: np.ndarray) -> np.ndarray:
        return 2 * np.sum(x) * np.ones_like(x)
    dy = df(np.array([1, 2]))  # @inspect dy @stepover

    text("다음 함수들은 입력 벡터의 차원 수와 관계없이 사용할 수 있습니다.") # @clear y dy
    y = f(np.array([1, 3, 0, -1]))  # @inspect y @stepover
    dy = df(np.array([1, 3, 0, -1]))  # @inspect dy @stepover


def computation_graphs():
    text("앞의 예처럼 함수의 기울기를 손으로 계산할 수 있습니다.")
    text("함수가 복잡해지면 계산이 길어지고 실수하기 쉽습니다.")

    text("복잡한 함수도 다음과 같은 기본 연산을 조합해 정의할 수 있습니다.")
    text("- 덧셈, 곱셈, 지수 함수(exp), 로그 함수(log) 등")

    text("자동 미분 중에서 **역방향 자동 미분**은 다음과 같이 동작합니다."), link("https://gwern.net/doc/ai/nn/1974-werbos.pdf", title="Werbos 1974")
    text("- 함수를 계산 그래프로 표현합니다.")
    text("- 그래프를 따라가면서 편미분을 재귀적으로 계산합니다.")

    text("PyTorch와 JAX 등 여러 라이브러리에서 자동 미분을 사용할 수 있습니다.")
    text("이번에는 PyTorch의 자동 미분 기능을 간단히 구현해 봅시다.")

    computation_graphs_example()
    computation_graphs_general()

    text("단원 정리")
    text("- 계산 그래프는 복잡한 함수를 기본 연산들의 관계로 표현합니다.")
    text("- 계산할 대상은 함숫값과 각 입력에 대한 기울기입니다.")
    text("- 여러 연산의 미분을 연결하는 수학적 성질은 연쇄 법칙입니다.")
    text("- 역전파를 사용하면 함숫값을 계산한 뒤 각 입력에 대한 기울기를 순서대로 구할 수 있습니다.")
    text("- 이 과정을 따라가면서 앞에서 배운 미분법을 확인할 수 있습니다.")


def computation_graphs_example():
    text("다음 함수를 계산 그래프로 표현해 봅시다.")
    def f(x1: float, x2: float) -> float:
        return (x1 + x2) ** 2

    x1 = Input("x1", np.array(2.0))  # @inspect x1
    x2 = Input("x2", np.array(3.0))  # @inspect x2 @stepover
    sum = Add("sum", x1, x2)  # @inspect sum  @stepover
    sum.forward()  # @inspect sum
    y = Squared("y", sum)  # @inspect y @stepover @clear sum
    y.forward()  # @inspect y

    text("지금까지 살펴본 계산 그래프의 구성은 다음과 같습니다.")  # @clear y
    text("- 입력 노드(잎 노드)는 `x1`처럼 주어진 값을 나타냅니다.")
    text("- 나머지 노드는 앞선 노드의 값에 적용할 기본 연산을 나타냅니다.")
    text("- `forward()`는 해당 노드의 값인 `value`를 계산합니다.")
    text("- 최종 계산 결과는 루트 노드에 있습니다. 예를 들어 `y`입니다.")

    text("이제 `dy/dx1`과 같은 편미분을 계산합니다.")

    text("다변수 미적분의 연쇄 법칙을 적용합니다.")
    image("images/chain_rule.png", width=400)
    link("https://stanford-cs221.github.io/autumn2023/modules/module.html#include=machine-learning%2Fbackpropagation.js&mode=print6pp", title="Reference: Autumn 2023 slides")

    text("dy/dx1을 계산해 봅시다.")
    y.grad = np.ones_like(y.value)  # @inspect y
    sum.grad = np.zeros_like(sum.value)  # @inspect y
    x1.grad = np.zeros_like(x1.value)  # @inspect y
    x2.grad = np.zeros_like(x2.value)  # @inspect y
    y.backward()  # @inspect y
    sum.backward()  # @inspect y

    text("각 노드에서 다음 절차를 따릅니다.")
    text("- `node.backward()`는 `node`가 입력으로 사용하는 각 노드의 편미분 값을 갱신합니다.")
    text("- 이를 호출하기 전에 `node.grad`와 모든 노드의 `value`가 계산되어 있어야 합니다.")


def computation_graphs_general():
    text("이 과정을 일반화한 **역전파** 알고리즘을 정의합니다.")
    text("- 입력 노드에서 루트 노드 방향으로 그래프를 순회하며 `forward`를 호출합니다.")
    text("- 루트 노드에서 입력 노드 방향으로 그래프를 순회하며 `backward`를 호출합니다.")

    text("앞에서 사용한 함수에 이 알고리즘을 적용해 봅시다.")
    x1 = Input("x1", np.array(2.0))  # @stepover
    x2 = Input("x2", np.array(3.0))  # @stepover
    sum = Add("sum", x1, x2)  # @stepover
    y = Squared("y", sum)  # @inspect y @stepover
    backpropagation(y)  # @inspect y

    text("처음 살펴본 선형 회귀 예제에도 적용해 봅시다.") # @clear x1 x2 sum y
    x = Input("x", np.array([[1., 2, 0], [0, -1, 1]]))  # @inspect x @stepover
    y = Input("y", np.array([[0.], [3]]))  # @inspect y @stepover
    w = Input("w", np.array([[1.], [0], [1]]))  # @inspect w @stepover
    predictions = Multiply("predictions", x, w)  # @inspect predictions @stepover @clear x w
    residuals = Subtract("residuals", predictions, y)  # @inspect residuals @stepover @clear predictions y
    losses = Squared("losses", residuals)  # @inspect losses @stepover @clear residuals
    ones = Input("ones", np.ones((1, 2)))  # @inspect ones @stepover
    total_loss = Multiply("total_loss", ones, losses)  # @inspect total_loss @stepover @clear ones losses
    backpropagation(total_loss)  # @inspect total_loss


class Node:
    """
    A node in the computation graph, which represents some computation of its dependencies.
    Each node has the following:
    - name (just for displaying)
    - dependencies (the nodes that this node depends on)
    - value (computed during the forward pass)
    - grad (computed during the backward pass)
    """
    def __init__(self, name: str, *dependencies):
        self.name = name
        self.dependencies = dependencies
        self.value = None
        self.grad = None
        self.forward()

    def forward(self):
        raise NotImplementedError

    def backward(self):
        raise NotImplementedError

    def asdict(self) -> dict:
        result = {
            "name": self.name,
            "value": self.value,
            "grad": self.grad,
        }
        if self.dependencies:
            result["dependencies"] = [dep.asdict() for dep in self.dependencies]
        return result

    def get_graphviz(self) -> Digraph:
        """
        Return a graph image of the computation graph.
        """
        dot = Digraph()
        visited = set()
        def recurse(node: Node):
            if id(node) in visited:
                return
            visited.add(id(node))
            for dep in node.dependencies:
                recurse(dep)
                dot.edge(str(id(dep)), str(id(node)))
            dot.node(str(id(node)), node.name)
        recurse(self)
        return dot

    
class Input(Node):
    """Represents an input (leaf node) in the computation graph."""
    def __init__(self, name: str, value: float):
        super().__init__(name)
        self.value = value

    def forward(self):
        # Value is already set
        pass
    
    def backward(self):
        # No dependencies
        pass


class Add(Node):
    """Add the dependencies."""
    def forward(self):  # @inspect self
        x, y = self.dependencies  # @inspect x.value y.value
        self.value = x.value + y.value  # @inspect self
    
    def backward(self):  # @inspect self
        x, y = self.dependencies
        x.grad += self.grad  # @inspect self
        y.grad += self.grad  # @inspect self


class Subtract(Node):
    """Add the dependencies."""
    def forward(self):  # @inspect self
        x, y = self.dependencies  # @inspect x.value y.value
        self.value = x.value - y.value  # @inspect self
    
    def backward(self):  # @inspect self
        x, y = self.dependencies
        x.grad += self.grad  # @inspect self
        y.grad -= self.grad  # @inspect self


class Multiply(Node):
    """Multiply the two dependencies."""
    def forward(self):
        x, y = self.dependencies  # @inspect x.value y.value
        self.value = x.value @ y.value  # @inspect self.value
    
    def backward(self):  # @inspect self
        x, y = self.dependencies
        x.grad += self.grad @ y.value.T  # @inspect self
        y.grad += x.value.T @ self.grad  # @inspect self


class DotProduct(Node):
    """Multiply the two dependencies."""
    def forward(self):
        x, y = self.dependencies  # @inspect x.value y.value
        self.value = x.value @ y.value  # @inspect self.value
    
    def backward(self):  # @inspect self
        x, y = self.dependencies
        x.grad += self.grad * y.value  # @inspect self
        y.grad += x.value * self.grad  # @inspect self


class Squared(Node):
    """Raise the first dependency to the power of the second dependency."""
    def forward(self):
        x, = self.dependencies  # @inspect x.value
        self.value = x.value ** 2  # @inspect self.value
    
    def backward(self):  # @inspect self
        x, = self.dependencies
        x.grad += 2 * x.value * self.grad  # @inspect self


def topological_sort(node: Node) -> list[Node]:
    """
    Return node, the dependencies of node, their dependencies, etc. in topological order.
    where a node follows its dependencies.
    """
    visited: set[int] = set()
    result: list[Node] = []

    def traverse(node: Node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for dep in node.dependencies:
            traverse(dep)
        result.append(node)

    traverse(node)
    return result


def backpropagation(root: Node):
    # Gather all the recursive dependencies of root in order for traversal.
    nodes = topological_sort(root)  # @stepover
    order = [node.name for node in nodes]  # @inspect order @stepover

    # Forward pass
    for node in nodes:  # @inspect node.name
        node.forward()  # @inspect root

    # Initialize all gradients to 0
    for node in nodes:  # @inspect node.name
        node.grad = np.zeros_like(node.value)  # @inspect root @stepover
    # ...except root
    root.grad = np.ones_like(root.value)  # @inspect root

    # Backward pass
    for node in reversed(nodes):  # @inspect node.name
        node.backward()  # @inspect root


if __name__ == "__main__":
    main()

