import os
from uuid import uuid4

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Customer Support Chat", page_icon="💬")
st.title("Customer Support Chat")


def _new_thread_id() -> str:
    return f"chat-{uuid4().hex[:8]}"


if "thread_ids" not in st.session_state:
    st.session_state.thread_ids = {"u1": _new_thread_id(), "u2": _new_thread_id()}

with st.sidebar:
    user_id = st.selectbox("Customer", ["u1", "u2"])
    if st.button("New chat", use_container_width=True):
        st.session_state.thread_ids[user_id] = _new_thread_id()
        st.rerun()
    st.caption(f"Thread ID: `{st.session_state.thread_ids[user_id]}`")
    st.caption(f"API: `{API_URL}`")

thread_id = st.session_state.thread_ids[user_id]


def _fetch_thread(uid: str, tid: str) -> dict | None:
    try:
        resp = requests.get(
            f"{API_URL}/threads/{tid}",
            params={"user_id": uid},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error ({resp.status_code}): {resp.text}")
    except requests.RequestException as exc:
        st.error(f"Cannot reach API at {API_URL}: {exc}")
    return None


@st.fragment(run_every=3)
def render_thread(uid: str, tid: str) -> None:
    data = _fetch_thread(uid, tid)
    if data is None:
        return

    for msg in data.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    is_pending = bool(data.get("pending"))
    updates = data.get("updates", [])
    if is_pending:
        st.warning("Pending admin review")
        for upd in updates:
            st.info(f"Admin update ({upd.get('action', '')}): {upd.get('message', '')}")
    elif updates:
        with st.expander("Previous admin updates"):
            for upd in updates:
                st.caption(f"({upd.get('action', '')} - {upd.get('status', '')}): {upd.get('message', '')}")

    prev_pending = st.session_state.get(f"pending_{tid}")
    st.session_state[f"pending_{tid}"] = is_pending
    if prev_pending is not None and prev_pending != is_pending:
        st.rerun()


render_thread(user_id, thread_id)

pending_now = bool(st.session_state.get(f"pending_{thread_id}", False))
prompt = st.chat_input(
    "Waiting for admin review..." if pending_now else "Ask about your order, policies, or refunds...",
    disabled=pending_now,
)

if prompt:
    with st.spinner("Sending..."):
        try:
            resp = requests.post(
                f"{API_URL}/chat",
                json={"user_id": user_id, "thread_id": thread_id, "message": prompt},
                timeout=60,
            )
            if resp.status_code == 409:
                st.warning("Pending admin review. Please wait for an admin decision.")
            elif resp.status_code != 200:
                st.error(f"API error ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            st.error(f"Cannot reach API at {API_URL}: {exc}")
    st.rerun()
