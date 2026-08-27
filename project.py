import operator
from typing import TypedDict, Annotated

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

GEMINI_API_KEY = "api key"
LOW_STOCK = 10

INVENTORY = [
    {"id": 1, "name": "Laptop",     "qty": 15, "price": 120000, "cost": 90000,  "category": "Electronics"},
    {"id": 2, "name": "Mouse",      "qty": 8,  "price": 2500,   "cost": 1500,   "category": "Electronics"},
    {"id": 3, "name": "Keyboard",   "qty": 5,  "price": 3500,   "cost": 2000,   "category": "Electronics"},
    {"id": 4, "name": "Desk Chair", "qty": 20, "price": 25000,  "cost": 15000,  "category": "Furniture"},
    {"id": 5, "name": "Notebook",   "qty": 3,  "price": 150,    "cost": 80,     "category": "Stationery"},
    {"id": 6, "name": "Pen Set",    "qty": 50, "price": 200,    "cost": 100,    "category": "Stationery"},
    {"id": 7, "name": "Monitor",    "qty": 7,  "price": 45000,  "cost": 32000,  "category": "Electronics"},
    {"id": 8, "name": "Headphones", "qty": 9,  "price": 8000,   "cost": 5000,   "category": "Electronics"},
]

SALES = [
    {"name": "Laptop",     "sold": 5,   "month": "2026-07"},
    {"name": "Mouse",      "sold": 20,  "month": "2026-07"},
    {"name": "Keyboard",   "sold": 15,  "month": "2026-07"},
    {"name": "Desk Chair", "sold": 3,   "month": "2026-07"},
    {"name": "Notebook",   "sold": 30,  "month": "2026-07"},
    {"name": "Pen Set",    "sold": 100, "month": "2026-07"},
    {"name": "Monitor",    "sold": 4,   "month": "2026-07"},
    {"name": "Headphones", "sold": 6,   "month": "2026-07"},
]

BLOCKED = ["hack", "steal", "illegal", "delete all"]

def guardrail(text):
    for word in BLOCKED:
        if word in text.lower():
            print(f"[BLOCKED] Restricted input detected: '{word}'")
            return False
    return True

def setup_vector_db():
    docs = []
    for item in INVENTORY:
        margin = ((item["price"] - item["cost"]) / item["price"]) * 100
        docs.append(
            f"{item['name']} in {item['category']}. "
            f"Stock: {item['qty']} units. Price: Rs.{item['price']}. "
            f"Profit margin: {margin:.1f}%."
        )
    return docs

def rag_search(collection, query):
    results = [doc for doc in collection if any(word in doc.lower() for word in query.lower().split())]
    return "\n".join(results[:3]) if results else "\n".join(collection[:3])

def get_inventory():
    result = "\nCurrent Inventory:\n"
    result += f"{'Name':<15} {'Stock':<8} {'Price':<12} {'Category'}\n"
    result += "-" * 50 + "\n"
    for item in INVENTORY:
        result += f"{item['name']:<15} {item['qty']:<8} Rs.{item['price']:<10} {item['category']}\n"
    return result

def check_low_stock():
    low = [i for i in INVENTORY if i["qty"] <= LOW_STOCK]
    if not low:
        return "All items are well stocked!"
    result = "\nLow Stock Alerts:\n"
    for item in low:
        result += f"  WARNING: {item['name']} - only {item['qty']} units left!\n"
    return result

def monthly_report():
    result = "\nMonthly Sales Report (2026-07):\n"
    result += f"{'Item':<15} {'Sold':<8} {'Revenue':<15} {'Profit':<15} {'Margin'}\n"
    result += "-" * 60 + "\n"
    for sale in SALES:
        item = next(i for i in INVENTORY if i["name"] == sale["name"])
        revenue = sale["sold"] * item["price"]
        profit  = sale["sold"] * (item["price"] - item["cost"])
        margin  = ((item["price"] - item["cost"]) / item["price"]) * 100
        result += f"{item['name']:<15} {sale['sold']:<8} Rs.{revenue:<13} Rs.{profit:<13} {margin:.1f}%\n"
    return result

def risk_analysis():
    risks = []
    for item in INVENTORY:
        margin = ((item["price"] - item["cost"]) / item["price"]) * 100
        if item["qty"] <= LOW_STOCK:
            risks.append(f"LOW STOCK: {item['name']} has only {item['qty']} units")
        if item["qty"] > 40:
            risks.append(f"OVERSTOCK: {item['name']} has {item['qty']} units")
        if margin < 20:
            risks.append(f"LOW MARGIN: {item['name']} only {margin:.1f}% margin")
    return "\nRisk Analysis:\n" + "\n".join(f"  - {r}" for r in risks) if risks else "No major risks!"

def run_tool(user_input):
    text = user_input.lower()
    if "low stock" in text or "alert" in text:
        return check_low_stock()
    elif "report" in text or "sales" in text or "profit" in text:
        return monthly_report()
    elif "risk" in text:
        return risk_analysis()
    else:
        return get_inventory()

class State(TypedDict):
    messages:  Annotated[list, operator.add]
    user_input: str
    rag_context: str
    tool_output: str
    final_response: str
    iterations: int

llm        = ChatGoogleGenerativeAI(model="gemini-3.6-flash", google_api_key=GEMINI_API_KEY)
collection = setup_vector_db()

def rag_node(state: State) -> State:
    context = rag_search(collection, state["user_input"])
    print("[RAG] Context retrieved")
    return {**state, "rag_context": context}

def tool_node(state: State) -> State:
    output = run_tool(state["user_input"])
    print("[TOOL] Tool executed")
    return {**state, "tool_output": output}

def agent_node(state: State) -> State:
    prompt = PromptTemplate(
        input_variables=["user_input", "rag_context", "tool_output"],
        template="""
You are an Inventory Management AI Agent.
Use the ReAct method: Reason about the data, then give clear actions.

User Question: {user_input}

Knowledge Base Context:
{rag_context}

Tool Data:
{tool_output}

Give a clear, concise, and helpful response with bullet points and recommendations.
"""
    )
    formatted = prompt.format(
        user_input=state["user_input"],
        rag_context=state["rag_context"],
        tool_output=state["tool_output"]
    )
    response = llm.invoke([HumanMessage(content=formatted)])

    text = ""
    if isinstance(response.content, list):
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                break
    else:
        text = response.content

    return {**state, "final_response": text, "iterations": state.get("iterations", 0) + 1}

def should_retry(state: State) -> str:
    if state.get("iterations", 0) >= 2:
        return "end"
    if len(state.get("final_response", "")) < 50:
        return "retry"
    return "end"

def build_agent():
    graph = StateGraph(State)
    graph.add_node("rag",   rag_node)
    graph.add_node("tools", tool_node)
    graph.add_node("agent", agent_node)
    graph.set_entry_point("rag")
    graph.add_edge("rag", "tools")
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("agent", should_retry, {"retry": "agent", "end": END})
    return graph.compile()

def main():
    print("=" * 55)
    print("   INVENTORY AI AGENT")
    print("   Gemini + LangGraph + RAG + Guardrails")
    print("=" * 55)
    print("\nAsk me anything:")
    print("  - show inventory")
    print("  - check low stock alerts")
    print("  - monthly sales report")
    print("  - analyze risks")
    print("\nType 'exit' to quit.\n")

    agent = build_agent()

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Goodbye!")
            break
        if not user_input:
            continue
        if not guardrail(user_input):
            print("Agent: Sorry, I cannot process that request.\n")
            continue

        print("\nAgent: Thinking...\n")
        result = agent.invoke(State(
            messages=[],
            user_input=user_input,
            rag_context="",
            tool_output="",
            final_response="",
            iterations=0
        ))
        print(f"Agent: {result['final_response']}\n")
        print("-" * 55)

if __name__ == "__main__":
    main()