from typing import Annotated, TypedDict
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from langchain.tools import tool
from langgraph.types import interrupt, Command
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
load_dotenv()
import os
if os.getenv("OPENAI_API_KEY"):
    print("API Key Found!")
else:
    print("Error: API Key Not Found")
    
llm = init_chat_model("gpt-5-mini", temperature=0.3)

class State(TypedDict):
    messages: Annotated[list, add_messages]

# ✅ Clear tool descriptions + typing
@tool
def get_crypto_price(symbol: str) -> float:
    """Get current price of a crypto coin by symbol."""
    return {"BTC":100,"SOL":10,"ETH":20}.get(symbol, 0.0)

@tool
def buy_crypto_coin(symbol: str, quantity: int) -> str:
    """Buy a crypto coin with given quantity."""
    decision = interrupt(f"Approve buying {quantity} {symbol}? (yes/no)")
    return f"Bought {quantity} {symbol}" if decision=="yes" else "Denied"

tools = [get_crypto_price, buy_crypto_coin]
llm_with_tools = llm.bind_tools(tools)

# ✅ System prompt added
def chat_bot(state: State):
    return {
        "messages": llm_with_tools.invoke(
            [SystemMessage(content="You are a crypto assistant. Use tools when needed.")]
            + state["messages"]
        )
    }

# Graph
builder = StateGraph(State)
builder.add_node("chat", chat_bot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chat")
builder.add_conditional_edges("chat", tools_condition)
builder.add_edge("tools", "chat")  # loop

graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "1"}}

# ✅ Correct input
r1 = graph.invoke({"messages": [HumanMessage(content="BTC price")]}, config=config)

r2 = graph.invoke({"messages": [HumanMessage(content="Buy 2 BTC")]}, config=config)

decision = input("yes/no: ").strip().lower()
r3 = graph.invoke(Command(resume=decision), config=config)

print(r3["messages"][-1].content)