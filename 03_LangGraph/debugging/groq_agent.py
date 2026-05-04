# %% [markdown]
## Debugging with LangGraph Studio and LangSmith

# **LangChain Studio** is a local UI for developing and debugging LangChain/LangGraph apps visually.
# It allows you to see the flow of data through your graph, inspect the state at each node, and understand how your agent is making decisions.
# You can also use it to test different inputs and see how your agent responds.
# It's focused on the development and debugging phase of your agent-building process.

# 1. add langgraph-cli[inmem] to our environment
# 2. Create a graph in the .py
# 3. Create a langgraph.json file with the graph reference and dependencies
# 4. Run uv run langgraph dev in the terminal to start the LangGraph Studio and see the graph in action

# %%

from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import END, START
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage
from IPython.display import Image, display

import os
from dotenv import load_dotenv

load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

os.environ["LANGCHAINAPI_KEY"]=os.getenv("LANGCHAIN_API_KEY")


class State(TypedDict):
    messages:Annotated[list[AnyMessage],add_messages]

model=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

def make_default_graph():
    graph_workflow=StateGraph(State)

    def call_model(state):
        return {"messages":[model.invoke(state['messages'])]}
    
    graph_workflow.add_node("agent", call_model)
    graph_workflow.add_edge("agent", END)
    graph_workflow.add_edge(START, "agent")

    agent=graph_workflow.compile()
    return agent

def make_alternative_graph():
    """Make a tool-calling agent"""

    @tool
    def add(a: float, b: float):
        """Adds two numbers."""
        return a + b

    model_with_tools = model.bind_tools([add])
    def call_model(state):
        return {"messages": [model_with_tools.invoke(state["messages"])]}

    def should_continue(state: State):
        if state["messages"][-1].tool_calls:
            return "tools"
        else:
            return END

    graph_workflow = StateGraph(State)

    graph_workflow.add_node("agent", call_model)
    graph_workflow.add_node("tools", ToolNode([add]))

    graph_workflow.add_edge(START, "agent")
    graph_workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )
    graph_workflow.add_edge("tools", "agent")

    agent = graph_workflow.compile()

    display(Image(agent.get_graph().draw_mermaid_png()))

    return agent

agent=make_alternative_graph()
# %%
