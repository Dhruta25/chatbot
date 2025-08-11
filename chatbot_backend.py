from langgraph.graph import StateGraph,START,END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI()

class chat(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def node1(state: chat):
    messages = state['messages']
    response = llm.invoke(messages)
    return {'messages' : [response]}

checkpointer = InMemorySaver()

graph = StateGraph(chat)
graph.add_node('node1', node1)
graph.add_edge(START,'node1')
graph.add_edge('node1',END)

chatbot = graph.compile(checkpointer = checkpointer)

result = chatbot.invoke(
    {
        "messages": [HumanMessage(content="Tell me about yourself")]
    },
    config={"configurable": {"thread_id": "test-thread"}}
)
print(result)


