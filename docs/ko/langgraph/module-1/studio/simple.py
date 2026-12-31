import random 
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 상태
class State(TypedDict):
    graph_state: str

# 조건부 간선
def decide_mood(state) -> Literal["node_2", "node_3"]:
    
    # 다음에 실행할 노드는 일반적으로 현재 상태에 따라 결정한다.
    user_input = state['graph_state'] 
    
    # 이 예제에서는 노드 2와 3을 각각 50% 확률로 선택한다.
    if random.random() < 0.5:

        # 50% 확률로 노드 2를 반환한다.
        return "node_2"
    
    # 50% 확률로 노드 3을 반환한다.
    return "node_3"

# 노드 목록
def node_1(state):
    print("---Node 1---")
    return {"graph_state":state['graph_state'] +" I am"}

def node_2(state):
    print("---Node 2---")
    return {"graph_state":state['graph_state'] +" happy!"}

def node_3(state):
    print("---Node 3---")
    return {"graph_state":state['graph_state'] +" sad!"}

# 그래프를 구성한다.
builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)
builder.add_edge(START, "node_1")
builder.add_conditional_edges("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# 그래프를 컴파일한다.
graph = builder.compile()