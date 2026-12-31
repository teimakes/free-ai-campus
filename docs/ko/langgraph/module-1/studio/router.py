from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

# 도구
def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

# 도구를 연결한 언어 모델
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([multiply])

# 노드
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# 그래프를 구성한다.
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # 어시스턴트의 마지막 메시지가 도구 호출이면 tools_condition이 도구 노드로 보낸다.
    # 어시스턴트의 마지막 메시지가 도구 호출이 아니면 tools_condition이 END로 보낸다.
    tools_condition,
)
builder.add_edge("tools", END)

# 그래프를 컴파일한다.
graph = builder.compile()