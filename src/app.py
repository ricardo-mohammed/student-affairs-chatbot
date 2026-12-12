import hashlib
import logging
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = (
    "models/chroma",
    "models/intent_classifier.joblib",
    "models/routing_thresholds.json",
    "data/processed/docs.json",
)
INPUTS = (
    "data/raw/faqs.csv",
    "data/raw/policies.md",
    "data/raw/validation_queries.csv",
    "data/raw/test_queries.csv",
    "src/ingest.py",
    "src/embed.py",
    "src/train_classifier.py",
    "src/tune_routing.py",
)
FINGERPRINT_PATH = "models/build_fingerprint.txt"
BUILD_SCRIPTS = ("ingest.py", "embed.py", "train_classifier.py", "tune_routing.py")

STUDENT_SUPPORT_URL = "https://studentsuccess.conestogac.on.ca/"
ESCALATION_MESSAGE = (
    "I couldn't find enough information to answer your question. "
    "Conestoga's Student Success team can help."
)
ANSWERED = "answered"
DISTANCE_REASON = "distance above threshold"
CONFIDENCE_REASON = "category confidence below threshold"
MODEL_REASON = "model could not answer from retrieved sources"
SUGGESTED_QUESTIONS = [
    ("Pay tuition", "How do I pay my tuition?"),
    ("Find my timetable", "Where can I see my class timetable?"),
    ("Apply for residence", "How do I apply for residence?"),
    ("Explore financial aid", "How do I apply for financial aid?"),
]

st.set_page_config(
    page_title="Student Affairs Chatbot",
    page_icon="🎓",
    initial_sidebar_state="auto",
)
if "messages" not in st.session_state:
    st.session_state.messages = []


def input_fingerprint() -> str:
    """Hash the raw data and build scripts that determine the saved artifacts."""
    digest = hashlib.sha256()
    for name in INPUTS:
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


@st.cache_resource
def prepare_knowledge_base() -> None:
    """Build the artifacts once per process when missing or the inputs changed."""
    fingerprint = input_fingerprint()
    fingerprint_file = ROOT / FINGERPRINT_PATH
    built = (
        fingerprint_file.read_text(encoding="utf-8").strip()
        if fingerprint_file.is_file()
        else ""
    )
    if built == fingerprint and all(
        (ROOT / artifact).exists() for artifact in ARTIFACTS
    ):
        return
    with st.spinner("Preparing the knowledge base, this takes a minute the first time..."):
        for script in BUILD_SCRIPTS:
            try:
                subprocess.run(
                    [sys.executable, f"src/{script}"],
                    check=True,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as error:
                tail = (error.stderr or "").strip().splitlines()[-5:]
                detail = "\n".join(tail or ["No error output."])
                st.error(f"Setup failed while running src/{script}:\n\n```\n{detail}\n```")
                st.stop()
        fingerprint_file.write_text(fingerprint, encoding="utf-8")


prepare_knowledge_base()

# Load these after the bootstrap: routing.py validates the saved artifacts on import.
from classifier import classify  # noqa: E402
from rag import generate, is_no_answer, parse_clarification, retrieve, retrieved_sources  # noqa: E402
from routing import CONFIDENCE_THRESHOLD, DISTANCE_THRESHOLD, route  # noqa: E402


def start_new_chat() -> None:
    st.session_state.messages = []
    st.session_state.pop("clarification_for", None)


with st.sidebar:
    st.subheader("Conestoga Student Affairs")
    st.button("New chat", on_click=start_new_chat, width="stretch")
    st.markdown(f"[Contact Student Success ↗]({STUDENT_SUPPORT_URL})")
    with st.expander("Demo settings"):
        show_details = st.checkbox("Show routing details", value=False)

st.html("""
<style>
    .student-hero {
        position: relative;
        overflow: hidden;
        isolation: isolate;
        display: grid;
        align-content: center;
        min-height: 11rem;
        padding: clamp(1.4rem, 4vw, 2.6rem);
        border-radius: 1.35rem;
        background: linear-gradient(115deg, #142c46, #163c55 72%, #0b615e);
        box-shadow: 0 12px 28px rgba(17, 42, 65, .12);
    }
    .student-hero::after {
        content: "";
        position: absolute;
        z-index: -1;
        inset: auto -2.5rem -10rem auto;
        width: 22rem;
        height: 22rem;
        border: 1px solid rgba(157, 230, 216, .32);
        border-radius: 50%;
        box-shadow: 0 0 0 1.8rem rgba(157, 230, 216, .10),
                    0 0 0 3.6rem rgba(157, 230, 216, .06);
        pointer-events: none;
    }
    .student-hero h1 {
        color: #fff;
        margin: 0 0 .55rem;
        padding: 0;
        font-size: clamp(1.8rem, 5vw, 2.85rem);
        font-weight: 700;
        line-height: 1.08;
        letter-spacing: -.035em;
    }
    .student-hero p {
        max-width: 29rem;
        margin: 0;
        color: #e0edf2;
        font-size: 1rem;
    }
</style>
<header class="student-hero">
    <h1>Student Affairs Chatbot</h1>
    <p>Find answers about tuition, course registration, housing, and other Conestoga student services.</p>
</header>
""")


def render(message: dict) -> None:
    """Draw one message inside the current chat container."""
    decision = message.get("decision")
    if decision == "escalate":
        st.warning(message["content"])
        st.markdown(f"[Get help from Student Success]({STUDENT_SUPPORT_URL})")
    else:
        st.markdown(message["content"])

    sources = message.get("sources", [])
    if sources:
        st.caption("Retrieved sources")
        for index, (title, url) in enumerate(sources, start=1):
            st.markdown(f"- [{index}. {title}](<{url}>)")

    if show_details and message.get("distance") is not None:
        # Show classifier results only in the optional demo details.
        if message.get("confidence") is not None:
            threshold = (
                "disabled until validation"
                if CONFIDENCE_THRESHOLD is None
                else f"{CONFIDENCE_THRESHOLD:.2%}"
            )
            st.caption(
                f"Category: {message['category']} · "
                f"Category confidence: {message['confidence']:.2%} · "
                f"Confidence threshold: {threshold}"
            )
        outcome = {"answer": ANSWERED, "escalate": "escalated", "clarify": "clarification requested"}
        st.caption(
            f"Distance {message['distance']:.2f} (threshold {DISTANCE_THRESHOLD}) · "
            f"{outcome[decision]} · {message['reason']}"
        )
        matches = message.get("matches", [])
        if matches:
            with st.expander(f"Retrieved matches ({len(matches)})"):
                for title, distance in matches:
                    st.write(f"{distance:.2f} · {title}")


def reply_to(prompt: str, *, follow_up_to: str = "", search_question: str = "") -> dict:
    """Retrieve context, route the question, and generate a reply when appropriate."""
    query = search_question or prompt
    if follow_up_to and not search_question:
        query = f"{follow_up_to}\nStudent clarification: {prompt}"
    reply = {"role": "assistant", "sources": []}
    try:
        # Classify the same request used for retrieval, including clarification.
        category, confidence = classify(query)
        chunks, distances = retrieve(query)
        best_distance = float(distances[0])
        # The existing router accepts confidence; its cutoff stays disabled.
        decision = route(best_distance, confidence=confidence)
        reply.update(
            category=category,
            confidence=confidence,
            distance=best_distance,
            matches=[(chunk.split("\n", 1)[0].strip(), float(distance))
                     for chunk, distance in zip(chunks, distances)],
        )
        if decision == "escalate":
            # Keep the distance reason separate from a future confidence cutoff.
            reason = (
                DISTANCE_REASON
                if best_distance > DISTANCE_THRESHOLD
                else CONFIDENCE_REASON
            )
            content = ESCALATION_MESSAGE
        else:
            content = generate(query, chunks)
            clarification, choices = parse_clarification(content)
            if clarification and not follow_up_to:
                content, decision, reason = clarification, "clarify", "student intent is unclear"
                reply["choices"] = choices
            elif clarification or not content or is_no_answer(content):
                content, decision, reason = ESCALATION_MESSAGE, "escalate", MODEL_REASON
            else:
                reason = ANSWERED
                reply["sources"] = retrieved_sources(chunks)
        reply.update(content=content, decision=decision, reason=reason)
    except Exception:
        logging.getLogger(__name__).exception("Could not complete a chat reply")
        return {
            "role": "assistant",
            "content": "The chatbot is temporarily unavailable. Please try again or use the Student Success link.",
        }
    return reply


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        render(message)

follow_up_to = st.session_state.get("clarification_for", "")
selected_label, selected_question = "", ""
if follow_up_to:
    choices = st.session_state.messages[-1].get("choices", [])
    with st.container(border=True):
        if choices:
            st.markdown("**Choose what you meant**")
            with st.container(horizontal=True):
                for index, (label, question) in enumerate(choices):
                    if st.button(label, key=f"clarification_{len(st.session_state.messages)}_{index}"):
                        selected_label, selected_question = label, question
        else:
            st.caption("Type your reply below to continue.")
elif not any(message["role"] == "user" for message in st.session_state.messages):
    with st.container(border=True):
        st.markdown("**Suggested questions**")
        with st.container(horizontal=True):
            for index, (label, question) in enumerate(SUGGESTED_QUESTIONS):
                if st.button(label, key=f"suggested_{index}"):
                    selected_label = question

placeholder = "Reply to the clarification…" if follow_up_to else "Ask a question about Conestoga"
typed_reply = st.chat_input(placeholder)
prompt = selected_label or (typed_reply or "").strip()
if prompt:
    st.session_state.pop("clarification_for", None)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching Conestoga sources..."):
            message = reply_to(prompt, follow_up_to=follow_up_to, search_question=selected_question)
        if message.get("decision") == "clarify":
            st.session_state.clarification_for = prompt
        st.session_state.messages.append(message)
        render(message)
    st.rerun()
