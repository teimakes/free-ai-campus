from pydantic import BaseModel, Field

from trustcall import create_extractor

from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.store.base import BaseStore
import configuration

# 언어 모델을 초기화한다.
model = ChatOpenAI(model="gpt-4o", temperature=0) 

# 스키마
class UserProfile(BaseModel):
    """ Profile of a user """
    user_name: str = Field(description="The user's preferred name")
    user_location: str = Field(description="The user's location")
    interests: list = Field(description="A list of the user's interests")

# 추출기를 만든다.
trustcall_extractor = create_extractor(
    model,
    tools=[UserProfile],
    tool_choice="UserProfile", # UserProfile 도구를 사용하도록 지정한다.
)

# 챗봇 지시문
MODEL_SYSTEM_MESSAGE = """You are a helpful assistant with memory that provides information about the user. 
If you have memory for this user, use it to personalize your responses.
Here is the memory (it may be empty): {memory}"""

# 추출 지시문
TRUSTCALL_INSTRUCTION = """Create or update the memory (JSON doc) to incorporate information from the following conversation:"""

def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):

    """Load memory from the store and use it to personalize the chatbot's response."""
    
    # 설정을 가져온다.
    configurable = configuration.Configuration.from_runnable_config(config)

    # 실행 설정에서 사용자 ID를 가져온다.
    user_id = configurable.user_id

    # 저장소에서 기억을 가져온다.
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")

    # 기억을 시스템 지시문에 넣을 형식으로 정리한다.
    if existing_memory and existing_memory.value:
        memory_dict = existing_memory.value
        formatted_memory = (
            f"Name: {memory_dict.get('user_name', 'Unknown')}\n"
            f"Location: {memory_dict.get('user_location', 'Unknown')}\n"
            f"Interests: {', '.join(memory_dict.get('interests', []))}"      
        )
    else:
        formatted_memory = None

    # 기억을 시스템 지시문에 넣을 형식으로 정리한다.
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=formatted_memory)

    # 저장한 기억과 대화 이력을 이용해 답한다.
    response = model.invoke([SystemMessage(content=system_msg)]+state["messages"])

    return {"messages": response}

def write_memory(state: MessagesState, config: RunnableConfig, store: BaseStore):

    """Reflect on the chat history and save a memory to the store."""
    
    # 설정을 가져온다.
    configurable = configuration.Configuration.from_runnable_config(config)

    # 실행 설정에서 사용자 ID를 가져온다.
    user_id = configurable.user_id

    # 저장소에서 기존 기억을 가져온다.
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")
        
    # 목록에서 프로필 값을 가져와 JSON 문서로 변환한다.
    existing_profile = {"UserProfile": existing_memory.value} if existing_memory else None
    
    # 추출기를 호출한다.
    result = trustcall_extractor.invoke({"messages": [SystemMessage(content=TRUSTCALL_INSTRUCTION)]+state["messages"], "existing": existing_profile})
    
    # 갱신된 프로필을 JSON 객체로 가져온다.
    updated_profile = result["responses"][0].model_dump()

    # 갱신된 프로필을 저장한다.
    key = "user_memory"
    store.put(namespace, key, updated_profile)

# 그래프를 정의한다.
builder = StateGraph(MessagesState,config_schema=configuration.Configuration)
builder.add_node("call_model", call_model)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", "write_memory")
builder.add_edge("write_memory", END)
graph = builder.compile()