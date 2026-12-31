from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage, RemoveMessage
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END

# 대화와 요약에 같은 모델을 사용한다.
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4o", temperature=0) 

# 메시지와 요약을 보관하는 상태 클래스
class State(MessagesState):
    summary: str
    
# 모델을 호출하는 절차를 정의한다.
def call_model(state: State):
    
    # 저장된 요약이 있으면 가져온다.
    summary = state.get("summary", "")

    # 요약이 있으면 모델에 보낼 메시지에 포함한다.
    if summary:
        
        # 요약을 시스템 메시지에 넣는다.
        system_message = f"Summary of conversation earlier: {summary}"

        # 요약 다음에 최근 메시지를 연결한다.
        messages = [SystemMessage(content=system_message)] + state["messages"]
    
    else:
        messages = state["messages"]
    
    response = model.invoke(messages)
    return {"messages": response}

# 대화를 종료할지 요약할지 결정한다.
def should_continue(state: State) -> Literal["summarize_conversation", "__end__"]:
    
    """Return the next node to execute."""
    
    messages = state["messages"]
    
    # 메시지가 여섯 개보다 많으면 대화를 요약한다.
    if len(messages) > 6:
        return "summarize_conversation"
    
    # 그 밖의 경우에는 종료한다.
    return END

def summarize_conversation(state: State):
    
    # 기존 요약이 있으면 먼저 가져온다.
    summary = state.get("summary", "")

    # 요약 지시문을 만든다.
    if summary:
        
        # 기존 요약이 있으면 지시문에 넣는다.
        summary_message = (
            f"This is summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
        
    else:
        # 기존 요약이 없으면 새로 작성하게 한다.
        summary_message = "Create a summary of the conversation above:"

    # 요약 지시문을 대화 이력 끝에 추가한다.
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = model.invoke(messages)
    
    # 가장 최근 메시지 두 개만 남기고 요약을 상태에 추가한다.
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": delete_messages}

# 새 그래프를 정의한다.
workflow = StateGraph(State)
workflow.add_node("conversation", call_model)
workflow.add_node(summarize_conversation)

# conversation 노드를 시작 노드로 지정한다.
workflow.add_edge(START, "conversation")
workflow.add_conditional_edges("conversation", should_continue)
workflow.add_edge("summarize_conversation", END)

# 컴파일한다.
graph = workflow.compile()