import streamlit as st
from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid

# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])

# ---------------------------------------------------------------
# NEW: generate_thread_title()
# Why: sidebar was showing raw UUIDs (str(thread_id)) which are
# meaningless to the user. This pulls the first HumanMessage from
# a thread's conversation and uses it (truncated) as a readable
# label, similar to how ChatGPT/Claude label chat history entries.
# No extra LLM call needed — just reads what's already stored.
# ---------------------------------------------------------------
def generate_thread_title(thread_id, max_len=40):
    messages = load_conversation(thread_id)
    for msg in messages:
        if isinstance(msg, HumanMessage):
            title = msg.content.strip().replace("\n", " ")
            return title[:max_len] + "..." if len(title) > max_len else title
    # Fallback: thread has no messages yet (e.g. just created via "New Chat")
    return "New Conversation"

# ---------------------------------------------------------------
# NEW: get_thread_title()
# Why: generate_thread_title() calls chatbot.get_state() which can
# be a bit expensive to run on every single Streamlit rerun for
# every thread in the sidebar. This caches the computed title in
# session_state so it's only computed once per thread per session.
# ---------------------------------------------------------------
def get_thread_title(thread_id):
    if "thread_titles" not in st.session_state:
        st.session_state["thread_titles"] = {}

    if thread_id not in st.session_state["thread_titles"]:
        st.session_state["thread_titles"][thread_id] = generate_thread_title(thread_id)

    return st.session_state["thread_titles"][thread_id]

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    # CHANGED: label is now a human-readable title instead of str(thread_id)
    label = get_thread_title(thread_id)

    # CHANGED: added a unique `key` to each button.
    # Why: multiple threads could end up with the same/similar title
    # text (e.g. two chats both starting with "Hi"), which previously
    # would've caused a Streamlit DuplicateWidgetID error since button
    # keys default to their label. Keying on thread_id guarantees uniqueness.
    if st.sidebar.button(label, key=f"thread_btn_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages

# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant message
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )

    # ---------------------------------------------------------------
    # NEW: invalidate cached title for this thread after first exchange.
    # Why: if this was a brand-new thread, get_thread_title() would have
    # cached "New Conversation" earlier in the run (before any message
    # existed). Now that a real user message has been sent, we clear the
    # cached entry so the next sidebar render picks up the real title
    # instead of being stuck showing "New Conversation" forever.
    # ---------------------------------------------------------------
    st.session_state.get("thread_titles", {}).pop(st.session_state["thread_id"], None)