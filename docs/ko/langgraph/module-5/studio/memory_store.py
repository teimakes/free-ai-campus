from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.store.base import BaseStore
import configuration

# 언어 모델을 초기화한다.
model = ChatOpenAI(model="gpt-4o", temperature=0) 

# 챗봇 지시문
MODEL_SYSTEM_MESSAGE = """You are a helpful assistant with memory that provides information about the user. 
If you have memory for this user, use it to personalize your responses.
Here is the memory (it may be empty): {memory}"""

# 대화 이력과 기존 기억을 바탕으로 새 기억을 만든다.
CREATE_MEMORY_INSTRUCTION = """"You are collecting information about the user to personalize your responses.

CURRENT USER INFORMATION:
{memory}

INSTRUCTIONS:
1. Review the chat history below carefully
2. Identify new information about the user, such as:
   - Personal details (name, location)
   - Preferences (likes, dislikes)
   - Interests and hobbies
   - Past experiences
   - Goals or future plans
3. Merge any new information with existing memory
4. Format the memory as a clear, bulleted list
5. If new information conflicts with existing memory, keep the most recent version

Remember: Only include factual information directly stated by the user. Do not make assumptions or inferences.

Based on the chat history below, please update the user information:"""

def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):

    """Load memory from the store and use it to personalize the chatbot's response."""
    
    # 설정을 가져온다.
    configurable = configuration.Configuration.from_runnable_config(config)

    # 실행 설정에서 사용자 ID를 가져온다.
    user_id = configurable.user_id

    # 저장소에서 기억을 가져온다.
    namespace = ("memory", user_id)
    key = "user_memory"
    existing_memory = store.get(namespace, key)

    # 기억을 추출한다.
    if existing_memory:
        # 값은 memory 키를 가진 사전이다.
        existing_memory_content = existing_memory.value.get('memory')
    else:
        existing_memory_content = "No existing memory found."

    # 기억을 시스템 지시문에 넣을 형식으로 정리한다.
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=existing_memory_content)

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

    # 기억을 추출한다.
    if existing_memory:
        # 값은 memory 키를 가진 사전이다.
        existing_memory_content = existing_memory.value.get('memory')
    else:
        existing_memory_content = "No existing memory found."
        
    # 기억을 시스템 지시문에 넣을 형식으로 정리한다.
    system_msg = CREATE_MEMORY_INSTRUCTION.format(memory=existing_memory_content)
    new_memory = model.invoke([SystemMessage(content=system_msg)]+state['messages'])

    # 저장소의 기존 기억을 갱신한다.
    key = "user_memory"
    store.put(namespace, key, {"memory": new_memory.content})

# 그래프를 정의한다.
builder = StateGraph(MessagesState,config_schema=configuration.Configuration)
builder.add_node("call_model", call_model)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", "write_memory")
builder.add_edge("write_memory", END)
graph = builder.compile()