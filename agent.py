import os
import operator
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver


class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def configure_provider_from_env() -> bool:
    project_dir = Path(__file__).resolve().parent
    env_path = project_dir / ".env"
    load_dotenv(dotenv_path=env_path, override=False)

    if os.getenv("OPENAI_API_KEY"):
        return True

    # LongCat: OpenAI 兼容
    if os.getenv("LONGCAT_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.getenv("LONGCAT_API_KEY") or ""
        os.environ["OPENAI_API_BASE"] = "https://api.longcat.chat/openai"
        os.environ.setdefault("OPENAI_MODEL", "LongCat-Flash-Chat")
        return True

    # OpenRouter: https://openrouter.ai/docs#python
    if os.getenv("OPENROUTER_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY") or ""
        os.environ["OPENAI_API_BASE"] = "https://openrouter.ai/api/v1"
        return True

    # DeepSeek: https://api-docs.deepseek.com/quickstart
    if os.getenv("DEEPSEEK_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY") or ""
        os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com/v1"
        # 深度思考模型需要另行设置；默认给聊天模型
        os.environ.setdefault("OPENAI_MODEL", "deepseek-chat")
        return True

    return False


def call_llm(state: State):
    model = os.getenv("OPENAI_MODEL")
    if model:
        llm = ChatOpenAI(model=model, temperature=0)
    else:
        llm = ChatOpenAI(temperature=0)
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def main():
    ok = configure_provider_from_env()
    graph = StateGraph(State)
    graph.add_node("llm", call_llm)
    graph.set_entry_point("llm")
    graph.add_edge("llm", END)

    app = graph.compile(checkpointer=InMemorySaver())

    print("最简单的 Agent 已就绪，下面演示一次调用：\n")
    result = app.invoke(
        {
            "messages": [HumanMessage(content="用一句话介绍你自己")],
        },
        config={"configurable": {"thread_id": "demo"}},
    )

    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print("Agent:", msg.content)
            break


if __name__ == "__main__":
    main()