import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Admin Approvals", page_icon="🛠️")
st.title("Admin Approvals")
st.caption(f"API: `{API_URL}`")


def _post_update(interrupt_id: str, message: str) -> None:
    if not message.strip():
        st.warning("Enter a message before sending an update.")
        return
    try:
        resp = requests.post(
            f"{API_URL}/update",
            json={"interrupt_id": interrupt_id, "message": message.strip()},
            timeout=15,
        )
        if resp.status_code == 200:
            st.success("Update sent to customer.")
        else:
            st.error(f"Update failed ({resp.status_code}): {resp.text}")
    except requests.RequestException as exc:
        st.error(f"Cannot reach API at {API_URL}: {exc}")


def _post_resume(interrupt_id: str, decision: str | None = None, message: str = "") -> None:
    payload: dict = {"interrupt_id": interrupt_id, "message": message.strip()}
    if decision is not None:
        payload["decision"] = decision
    try:
        resp = requests.post(f"{API_URL}/resume", json=payload, timeout=60)
        if resp.status_code == 200:
            st.success("Decision submitted.")
            st.rerun()
        elif resp.status_code == 409:
            st.warning("This request was already decided.")
            st.rerun()
        else:
            st.error(f"Resume failed ({resp.status_code}): {resp.text}")
    except requests.RequestException as exc:
        st.error(f"Cannot reach API at {API_URL}: {exc}")


@st.fragment(run_every=3)
def render_pending() -> None:
    try:
        resp = requests.get(f"{API_URL}/pending", timeout=10)
        if resp.status_code != 200:
            st.error(f"API error ({resp.status_code}): {resp.text}")
            return
        items = resp.json().get("items", [])
    except requests.RequestException as exc:
        st.error(f"Cannot reach API at {API_URL}: {exc}")
        return

    if not items:
        st.info("No pending admin requests.")
        return

    for item in items:
        intr_id = item["interrupt_id"]
        action = item.get("action", "help")
        details = item.get("details", {})
        updates = item.get("updates", [])

        with st.container(border=True):
            st.subheader(f"{action.title()} Request — {item['user_id']}")
            st.caption(f"Thread: `{item['thread_id']}` | Interrupt: `{intr_id}`")

            if action == "refund":
                st.write(f"**Order:** {details.get('order_id')}")
                st.write(f"**Amount:** ${details.get('amount')}")
                st.write(f"**Reason:** {details.get('reason')}")
            else:
                st.write(f"**Query:** {details.get('query', details)}")

            if updates:
                st.markdown("**Sent updates:**")
                for upd in updates:
                    st.caption(f"- {upd.get('message', '')}")

            if action == "refund":
                msg = st.text_input("Optional message", key=f"msg_{intr_id}")
                col1, col2, col3 = st.columns(3)
                if col1.button("Approve", key=f"approve_{intr_id}", type="primary", use_container_width=True):
                    _post_resume(intr_id, decision="approve", message=msg)
                if col2.button("Reject", key=f"reject_{intr_id}", use_container_width=True):
                    _post_resume(intr_id, decision="reject", message=msg)
                if col3.button("Send update", key=f"update_{intr_id}", use_container_width=True):
                    _post_update(intr_id, msg)
            else:
                msg = st.text_area("Reply or update message", key=f"msg_{intr_id}")
                col1, col2 = st.columns(2)
                if col1.button("Reply", key=f"reply_{intr_id}", type="primary", use_container_width=True):
                    if not msg.strip():
                        st.warning("Enter a reply message.")
                    else:
                        _post_resume(intr_id, message=msg)
                if col2.button("Send update", key=f"update_{intr_id}", use_container_width=True):
                    _post_update(intr_id, msg)


render_pending()
