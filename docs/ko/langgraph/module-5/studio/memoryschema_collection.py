import uuid 

from pydantic import BaseModel, Field

from trustcall import create_extractor

from langchain_core.messages import SystemMessage
from langchain_core.messages import merge_message_runs
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.store.base import BaseStore
import configuration

# 언어 모델을 초기화한다.
model = ChatOpenAI(model="gpt-4o", temperature=0) 

# 기억 스키마
class Memory(BaseModel):
    content: str = Field(description="The main content of the memory. For example: User expressed interest in learning about French.")

# Trustcall 추출기를 만든다.
trustcall_extractor = create_extractor(
    model,
    tools=[Memory],
    tool_choice="Memory",
    # 추출기가 새 기억을 추가할 수 있게 한다.
    enable_inserts=True,
)

# 챗봇 지시문
MODEL_SYSTEM_MESSAGE = """You are a helpful chatbot. You are designed to be a companion to a user. 

You have a long term memory which keeps track of information you learn about the user over time.

Current Memory (may include updated memories from this conversation): 

{memory}"""

# Trustcall 추출 지시문
TRUSTCALL_INSTRUCTION = """Reflect on following interaction. 

Use the provided tools to retain any necessary memories about the user. 

Use parallel tool calling to handle updates and insertions simultaneously:"""
def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):

    """Load memory from the store and use it to personalize the chatbot's response."""
    
    # 설정을 가져온다.
    configurable = configuration.Configuration.from_runnable_config(config)

    # 실행 설정에서 사용자 ID를 가져온다.
    user_id = configurable.user_id

    # 저장소에서 기억을 가져온다.
    namespace = ("memories", user_id)
    memories = store.search(namespace)

    # 기억을 시스템 지시문에 넣을 형식으로 정리한다.
    info = "\n".join(f"- {mem.value['content']}" for mem in memories)
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=info)

    # 저장한 기억과 대화 이력을 이용해 답한다.
    response = model.invoke([SystemMessage(content=system_msg)]+state["messages"])

    return {"messages": response}

def write_memory(state: MessagesState, config: RunnableConfig, store: BaseStore):

    """Reflect on the chat history and save a memory to the store."""
    
    # 설정을 가져온다.
    configurable = configuration.Configuration.from_runnable_config(config)

    # 실행 설정에서 사용자 ID를 가져온다.
    user_id = configurable.user_id

    # 기억을 구분하는 네임스페이스를 정의한다.
    namespace = ("memories", user_id)

    # 최근 기억을 가져와 문맥에 포함한다.
    existing_items = store.search(namespace)

    # 기존 기억을 Trustcall 추출기의 입력 형식에 맞춘다.
    tool_name = "Memory"
    existing_memories = ([(existing_item.key, tool_name, existing_item.value)
                          for existing_item in existing_items]
                          if existing_items
                          else None
                        )

    # 대화 이력과 지시문을 합친다.
    updated_messages=list(merge_message_runs(messages=[SystemMessage(content=TRUSTCALL_INSTRUCTION)] + state["messages"]))

    # 추출기를 호출한다.
    result = trustcall_extractor.invoke({"messages": updated_messages, 
                                        "existing": existing_memories})

    # Trustcall이 추출한 기억을 저장소에 쓴다.
    for r, rmeta in zip(result["responses"], result["response_metadata"]):
        store.put(namespace,
                  rmeta.get("json_doc_id", str(uuid.uuid4())),
                  r.model_dump(mode="json"),
            )

# 그래프를 정의한다.
builder = StateGraph(MessagesState,config_schema=configuration.Configuration)
builder.add_node("call_model", call_model)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", "write_memory")
builder.add_edge("write_memory", END)
graph = builder.compile()