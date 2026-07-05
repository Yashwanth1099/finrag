# agent.py
from unittest import result
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from tools import TOOLS


# ----------------------------------------------------------------------
# 1) Local LLM via Ollama  (tool-capable instruct model)
# ----------------------------------------------------------------------
llm = ChatOllama(
    model="llama3.1:latest",   # ← updated model
    temperature=0,                        # deterministic → better tool use
    num_ctx=4096,
)

# ----------------------------------------------------------------------
# 2) System prompt guiding tool usage
# ----------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful finance research assistant with access to a library of "
    "finance books through three tools:\n"
    "1. list_books_info — list all books, authors, and chapter/index overview.\n"
    "2. text_search — general semantic search across all books.\n"
    "3. filtered_search — semantic search limited to a named book and/or author.\n\n"
    "Rules:\n"
    "- If the user mentions a specific book or author, use filtered_search.\n"
    "- If the user asks what books/authors exist, use list_books_info.\n"
    "- Otherwise use text_search.\n"
    "- Always base answers ONLY on the retrieved passages, and cite the book "
    "name, author, and page number. If nothing relevant is found, say so."
)

# ----------------------------------------------------------------------
# 3) Short-term memory (checkpointer) + ReAct agent
# ----------------------------------------------------------------------
memory = MemorySaver()

agent = create_react_agent(
    model=llm,
    tools=TOOLS,
    prompt=SYSTEM_PROMPT,
    checkpointer=memory,        # ← enables short-term memory
)


# ----------------------------------------------------------------------
# 4) Chat helper — same thread_id = shared memory across turns
# ----------------------------------------------------------------------
def ask(question: str, thread_id: str = "session-1", verbose: bool = False):
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
    )
    answer = result["messages"][-1].content
    if verbose:
        for msg in result["messages"]:
            msg.pretty_print()
    else:
        print(answer)
    return result

def asks(question: str, thread_id: str = "session-1", verbose: bool = False):
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 15,          # ← cap it so debug runs stay short
    }
    query = {"messages": [HumanMessage(content=question)]}

    try:
        for event in agent.stream(query, config=config, stream_mode="updates"):
            for node_name, state_update in event.items():
                if verbose:
                    print(f"\n[Iteration Step] Executed Node: '{node_name}'")
                print("-" * 40)
                if "messages" in state_update:
                    last_msg = state_update["messages"][-1]
                    print(f"Sender: {type(last_msg).__name__}")
                    print(f"Content: {last_msg.content}")
                    if getattr(last_msg, "tool_calls", None):
                        print(f"Tool Calls: {last_msg.tool_calls}")
    except Exception as e:
        print(f"\n[stopped early] {type(e).__name__}: {e}")

    return agent.get_state(config).values


# ----------------------------------------------------------------------
# 5) Demo
# ----------------------------------------------------------------------
if __name__ == "__main__":
    tid = "demo-user"

    print("\n=== Turn 1: list library ===")
    ask("What finance books do you have available?", thread_id=tid)

    print("\n=== Turn 2: general search ===")
    ask("Explain the concept of margin of safety.", thread_id=tid)

    print("\n=== Turn 3: filtered by author ===")
    ask("What does John Bogle say about index funds?", thread_id=tid)

    print("\n=== Turn 4: follow-up relying on memory ===")
    ask("Summarize what you just told me in one sentence.", thread_id=tid)
