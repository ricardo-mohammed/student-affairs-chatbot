import streamlit as st

from rag import answer

st.set_page_config(page_title="Student Affairs Chatbot", page_icon="🎓")

st.title("🎓 Student Affairs Chatbot")
st.caption(
    "Ask about tuition, registration, exams, housing, and other student services. "
    "Answers come from the indexed university FAQ."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! What would you like to know about student affairs?",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("distance") is not None:
            st.caption(f"Best match distance: {message['distance']:.4f}")

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the FAQ..."):
            try:
                reply, best_distance = answer(prompt)
            except Exception as exc:
                reply, best_distance = f"Sorry, I couldn't answer that: {exc}", None
        st.markdown(reply)
        if best_distance is not None:
            st.caption(f"Best match distance: {best_distance:.4f}")

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "distance": best_distance}
    )
