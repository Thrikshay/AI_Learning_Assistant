import os
from datetime import datetime
from uuid import uuid4
from typing import Literal

from typing_extensions import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime
from langgraph.types import interrupt, Command


# =====================================================
# MODEL CONFIGURATION
# =====================================================

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0
)


# =====================================================
# MEMORY CONFIGURATION
# =====================================================

store = InMemoryStore()
checkpointer = InMemorySaver()


# =====================================================
# CONTEXT
# =====================================================

class Context(TypedDict):
    user_id: str


# =====================================================
# STATE
# =====================================================

class State(TypedDict, total=False):
    user_input: str
    intent: str
    topic: str
    note: str
    response: str
    question: str
    answer: str


# =====================================================
# ROUTER OUTPUT
# =====================================================

class RouterOutput(BaseModel):
    intent: Literal[
        "explain",
        "save_note",
        "get_notes",
        "quiz",
        "review",
        "unknown"
    ]

    topic: str = ""
    note: str = ""


router_llm = llm.with_structured_output(RouterOutput)


# =====================================================
# ROUTER NODE
# =====================================================

def router(state: State):
    prompt = f"""
    Identify the intention of the user.

    Available intentions:

    explain:
    Learn or understand a technical topic.

    save_note:
    Save an important learning note.

    get_notes:
    Retrieve previously saved notes.

    quiz:
    Take a quiz on a technical topic.

    review:
    Review previous learning activity.

    unknown:
    Request does not match any category.

    Extract the topic if available.

    Extract the note content if the user wants
    to save a note.

    User Input:
    {state["user_input"]}
    """

    result = router_llm.invoke(prompt)

    return {
        "intent": result.intent,
        "topic": result.topic,
        "note": result.note
    }


# =====================================================
# ROUTING FUNCTION
# =====================================================

def route_intent(state: State):
    return state.get("intent", "unknown")


# =====================================================
# SAVE ACTIVITY
# =====================================================

def save_activity(
    runtime: Runtime[Context],
    activity_type: str,
    content: str
):
    user_id = runtime.context["user_id"]

    runtime.store.put(
        (user_id, "activities"),
        str(uuid4()),
        {
            "type": activity_type,
            "content": content,
            "time": datetime.now().isoformat()
        }
    )


# =====================================================
# EXPLAIN TOPIC
# =====================================================

def explain_topic(
    state: State,
    runtime: Runtime[Context]
):
    topic = state.get("topic") or state["user_input"]

    prompt = f"""
    You are an AI Learning Assistant.

    Explain the following technical topic
    in simple and understandable language.

    Include examples where appropriate.

    Topic:
    {topic}

    User Request:
    {state["user_input"]}
    """

    result = llm.invoke(prompt)

    save_activity(
        runtime,
        "Learning",
        topic
    )

    return {
        "response": result.content
    }


# =====================================================
# NOTES NODE
# =====================================================

def notes_node(
    state: State,
    runtime: Runtime[Context]
):
    user_id = runtime.context["user_id"]
    namespace = (user_id, "notes")

    if state["intent"] == "save_note":

        note = state.get("note", "")

        if not note.strip():
            return {
                "response": "Please provide a note to save."
            }

        runtime.store.put(
            namespace,
            str(uuid4()),
            {
                "note": note,
                "time": datetime.now().isoformat()
            }
        )

        save_activity(
            runtime,
            "Note Saved",
            note
        )

        return {
            "response": "Your note has been saved successfully."
        }

    else:
        notes = runtime.store.search(
            namespace,
            limit=100
        )

        if not notes:
            return {
                "response": "You have no saved notes."
            }

        result = "Your Saved Notes:\n"

        for index, item in enumerate(notes, start=1):
            result += f"\n{index}. {item.value['note']}"

        return {
            "response": result
        }


# =====================================================
# QUIZ GENERATION
# =====================================================

def quiz_node(state: State):

    topic = state.get("topic", "")

    if not topic.strip():
        topic = "General Programming"

    prompt = f"""
    Generate one technical quiz question
    about {topic}.

    Provide only the question.

    Do not provide the answer.
    """

    result = llm.invoke(prompt)

    return {
        "topic": topic,
        "question": result.content
    }


# =====================================================
# HUMAN IN THE LOOP
# =====================================================

def quiz_answer_node(state: State):

    answer = interrupt(state["question"])

    return {
        "answer": answer
    }


# =====================================================
# QUIZ EVALUATION
# =====================================================

def evaluate_quiz(
    state: State,
    runtime: Runtime[Context]
):

    prompt = f"""
    You are a technical quiz evaluator.

    Question:
    {state["question"]}

    User Answer:
    {state["answer"]}

    Evaluate the answer.

    Provide:

    1. Correct or Incorrect
    2. Correct Answer
    3. Short Explanation
    4. Score out of 10
    """

    result = llm.invoke(prompt)

    save_activity(
        runtime,
        "Quiz",
        f"""
Topic: {state['topic']}

Question:
{state['question']}

Answer:
{state['answer']}

Evaluation:
{result.content}
"""
    )

    return {
        "response": result.content
    }


# =====================================================
# REVIEW ACTIVITY
# =====================================================

def review_activity(
    state: State,
    runtime: Runtime[Context]
):
    user_id = runtime.context["user_id"]

    activities = runtime.store.search(
        (user_id, "activities"),
        limit=100
    )

    if not activities:
        return {
            "response": "No previous learning activity found."
        }

    activities = sorted(
        activities,
        key=lambda item: item.value["time"],
        reverse=True
    )

    result = "Your Learning Activities:\n"

    for index, item in enumerate(activities, start=1):

        activity = item.value

        result += (
            f"\n{index}. {activity['type']}\n"
            f"Content: {activity['content']}\n"
            f"Time: {activity['time']}\n"
        )

    return {
        "response": result
    }


# =====================================================
# UNKNOWN NODE
# =====================================================

def unknown_node(state: State):
    return {
        "response": (
            "I can help you learn technical topics, "
            "save notes, retrieve notes, take quizzes, "
            "and review your learning activities."
        )
    }


# =====================================================
# RETURN RESPONSE
# =====================================================

def return_response(state: State):
    return {
        "response": state["response"]
    }


# =====================================================
# BUILD GRAPH
# =====================================================

builder = StateGraph(
    State,
    context_schema=Context
)

builder.add_node("router", router)
builder.add_node("explain", explain_topic)
builder.add_node("notes", notes_node)
builder.add_node("quiz", quiz_node)
builder.add_node("quiz_answer", quiz_answer_node)
builder.add_node("evaluate_quiz", evaluate_quiz)
builder.add_node("review", review_activity)
builder.add_node("unknown", unknown_node)
builder.add_node("return_response", return_response)


# =====================================================
# EDGES
# =====================================================

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    route_intent,
    {
        "explain": "explain",
        "save_note": "notes",
        "get_notes": "notes",
        "quiz": "quiz",
        "review": "review",
        "unknown": "unknown"
    }
)

builder.add_edge("explain", "return_response")
builder.add_edge("notes", "return_response")

builder.add_edge("quiz", "quiz_answer")
builder.add_edge("quiz_answer", "evaluate_quiz")
builder.add_edge("evaluate_quiz", "return_response")

builder.add_edge("review", "return_response")
builder.add_edge("unknown", "return_response")

builder.add_edge("return_response", END)


# =====================================================
# COMPILE GRAPH
# =====================================================

graph = builder.compile(
    checkpointer=checkpointer,
    store=store
)


# =====================================================
# CONFIGURATION
# =====================================================

config = {
    "configurable": {
        "thread_id": "1"
    }
}

context = {
    "user_id": "user_1"
}


# =====================================================
# CHAT LOOP
# =====================================================

print("AI Learning Assistant")
print("Type 'exit' to quit.")

while True:

    user_input = input("\nYou: ").strip()

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    if not user_input:
        continue

    result = graph.invoke(
        {
            "user_input": user_input
        },
        config=config,
        context=context
    )

    while result.get("__interrupt__"):

        question = result["__interrupt__"][0].value

        print("\nAssistant:", question)

        user_answer = input("\nYour Answer: ")

        result = graph.invoke(
            Command(resume=user_answer),
            config=config,
            context=context
        )

    print("\nAssistant:", result["response"])
