import streamlit as st

from rag import generate, is_no_answer, retrieve
from routing import DISTANCE_THRESHOLD, route

ESCALATION_MESSAGE = (
    "I'm not confident I can answer this one, so I'm passing it to a Student Affairs "
    "advisor who will follow up with you."
)
ANSWERED = "answered"
DISTANCE_REASON = "distance above threshold"
MODEL_REASON = "model could not answer from FAQs"

st.set_page_config(page_title="Student Affairs Chatbot", page_icon="🎓")

st.title("🎓 Student Affairs Chatbot")
st.caption(
    "Ask about tuition, registration, exams, housing, and other student services. "
    "Answers come from the indexed university FAQ."
)
show_details = st.sidebar.checkbox("Show routing details", value=False)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! What would you like to know about student affairs?",
        }
    ]


def render(message: dict) -> None:
    """Draw one message inside the current chat container."""
    if message.get("decision") == "escalate":
        st.warning(message["content"])
    else:
        st.markdown(message["content"])
    if show_details and message.get("distance") is not None:
        outcome = "escalated" if message.get("decision") == "escalate" else "answered"
        caption = (
            f"Distance {message['distance']:.2f} (threshold {DISTANCE_THRESHOLD}) · "
            f"{outcome} · {message.get('reason') or outcome}"
        )
        if message.get("closest_faq"):
            caption += f"  \nClosest FAQ: {message['closest_faq']}"
        st.caption(caption)


def reply_to(prompt: str) -> dict:
    """Retrieve, route, and call the LLM only when the question looks answerable."""
    try:
        chunks, distances = retrieve(prompt)
        best_distance = float(distances[0])
        faq_question = chunks[0].split("\n", 1)[0].strip()
        closest_faq = faq_question[:100] + "..." if len(faq_question) > 100 else faq_question
        decision = route(best_distance)
        if decision == "escalate":
            content, reason = ESCALATION_MESSAGE, DISTANCE_REASON
        else:
            content = generate(prompt, chunks)
            reason = ANSWERED
            if is_no_answer(content):
                content, decision, reason = ESCALATION_MESSAGE, "escalate", MODEL_REASON
    except Exception as exc:
        content = f"Sorry, I couldn't answer that: {exc}"
        best_distance, decision, reason, closest_faq = None, None, None, None
    return {
        "role": "assistant",
        "content": content,
        "distance": best_distance,
        "decision": decision,
        "reason": reason,
        "closest_faq": closest_faq,
    }


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        render(message)

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the FAQ..."):
            message = reply_to(prompt)
        st.session_state.messages.append(message)
        render(message)
