from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# 1. State
class State(TypedDict):
    topic: str
    joke: str

# 2. Nodes function
def generate_joke(state:State):
    topic = state["topic"]

    response = model.invoke([
        {"role":"user", "content": f"Tell me a joke about {topic}"}
    ])

    return {"joke": response.content}

builder = StateGraph(State)
builder.add_node("generate_joke",generate_joke)

# 3. Edge
builder.add_edge(START,"generate_joke") 
builder.add_edge("generate_joke",END)

graph = builder.compile()

# result = graph.invoke({"topic":"dogs"})
# print(result["joke"])

# png_data = graph.get_graph().draw_mermaid_png()
# with open("graph.png", "wb") as f:
#     f.write(png_data)