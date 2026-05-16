import json
import os
import random
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Deep Learning Mastery",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css(theme: str) -> None:
    dark = theme == "Dark"
    bg = "#070B14" if dark else "#F7FAFC"
    panel = "rgba(15, 23, 42, 0.72)" if dark else "rgba(255, 255, 255, 0.82)"
    text = "#E2E8F0" if dark else "#172033"
    muted = "#94A3B8" if dark else "#526075"
    border = "rgba(255,255,255,0.10)" if dark else "rgba(15,23,42,0.10)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {bg};
            color: {text};
        }}
        h1, h2, h3 {{
            color: #38E8FF !important;
            letter-spacing: 0;
        }}
        [data-testid="stSidebar"] {{
            background: {panel};
            border-right: 1px solid {border};
            backdrop-filter: blur(16px);
        }}
        .hero {{
            padding: 28px 30px;
            border: 1px solid {border};
            background: linear-gradient(135deg, rgba(56,232,255,0.18), rgba(139,92,246,0.16));
            border-radius: 12px;
            margin-bottom: 20px;
        }}
        .hero p, .muted {{
            color: {muted};
        }}
        .metric-card {{
            padding: 20px;
            border: 1px solid {border};
            background: {panel};
            border-radius: 10px;
            min-height: 112px;
        }}
        .metric-card h3 {{
            margin: 0;
            color: {text} !important;
            font-size: 2rem;
        }}
        .metric-card p {{
            margin: 6px 0 0;
            color: {muted};
        }}
        .topic-pill {{
            display: inline-block;
            margin: 4px 6px 4px 0;
            padding: 6px 10px;
            border: 1px solid {border};
            border-radius: 999px;
            color: {text};
            background: {panel};
            font-size: 0.88rem;
        }}
        .callout {{
            padding: 16px 18px;
            border-left: 4px solid #38E8FF;
            background: {panel};
            border-radius: 8px;
            color: {text};
        }}
        .small-label {{
            color: {muted};
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_phases() -> list[str]:
    return sorted(
        d
        for d in os.listdir(BASE_DIR)
        if os.path.isdir(os.path.join(BASE_DIR, d)) and d.startswith("Phase_")
    )


@st.cache_data
def get_topics(phase: str) -> list[str]:
    phase_dir = os.path.join(BASE_DIR, phase)
    return sorted(
        d
        for d in os.listdir(phase_dir)
        if os.path.isdir(os.path.join(phase_dir, d))
    )


@st.cache_data
def course_index() -> list[dict]:
    rows = []
    for phase in get_phases():
        for topic in get_topics(phase):
            rows.append(
                {
                    "phase": phase,
                    "topic": topic,
                    "phase_label": clean_name(phase),
                    "topic_label": clean_name(topic),
                    "path": os.path.join(BASE_DIR, phase, topic),
                }
            )
    return rows


def clean_name(name: str) -> str:
    parts = name.split("_")
    if parts and parts[0].isdigit():
        parts = parts[1:]
    if len(parts) > 1 and parts[0] == "Phase":
        parts = parts[2:]
    return " ".join(parts)


def read_text(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def read_json(path: str) -> dict | None:
    content = read_text(path)
    if not content:
        return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def phase_progress() -> pd.DataFrame:
    rows = []
    for phase in get_phases():
        topics = get_topics(phase)
        rows.append(
            {
                "Phase": clean_name(phase),
                "Topics": len(topics),
                "Completion": min(100, 12 + len(topics) * 3),
            }
        )
    return pd.DataFrame(rows)


def gpu_status() -> dict:
    status = {"available": False, "name": "No GPU detected", "memory": "N/A"}
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            status["available"] = True
            status["name"] = torch.cuda.get_device_name(idx)
            status["memory"] = f"{props.total_memory / 1024**3:.1f} GB"
    except Exception:
        pass
    return status


def render_metric(label: str, value: str, detail: str) -> None:
    st.markdown(
        f"<div class='metric-card'><h3>{value}</h3><p>{label}</p><p class='muted'>{detail}</p></div>",
        unsafe_allow_html=True,
    )


def render_home() -> None:
    rows = course_index()
    phases = get_phases()
    gpu = gpu_status()

    st.markdown(
        """
        <div class="hero">
            <div class="small-label">Beginner to research-level AI engineering</div>
            <h1>Deep Learning Mastery</h1>
            <p>A premium bootcamp for neural networks, CNNs, RNNs, transformers, LLMs, generative AI, RAG, deployment, and production AI systems.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric("Learning Phases", str(len(phases)), "Full AI roadmap")
    with c2:
        render_metric("Topics", str(len(rows)), "Every topic has 8 files")
    with c3:
        render_metric("GPU Status", "Ready" if gpu["available"] else "CPU", gpu["name"])
    with c4:
        render_metric("Portfolio Projects", "13+", "Beginner to advanced")

    st.subheader("Learning Roadmap")
    df = phase_progress()
    fig = px.bar(
        df,
        x="Completion",
        y="Phase",
        orientation="h",
        color="Topics",
        color_continuous_scale="Teal",
        template="plotly_dark",
        height=720,
    )
    fig.update_layout(margin=dict(l=8, r=8, t=20, b=8), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily AI Challenge")
    challenges = [
        "Derive one gradient step for a single neuron.",
        "Draw a CNN feature map pipeline from memory.",
        "Explain self-attention with query, key, and value tensors.",
        "Build a tiny RAG retrieval sketch using three documents.",
        "Compare LoRA and full fine-tuning in five bullet points.",
    ]
    st.info(random.choice(challenges))


def render_course_modules() -> None:
    rows = course_index()
    query = st.sidebar.text_input("Search topics", placeholder="attention, CNN, RAG...")
    phases = get_phases()

    if query:
        matches = [row for row in rows if query.lower() in f"{row['phase_label']} {row['topic_label']}".lower()]
        if not matches:
            st.warning("No matching topics found.")
            return
        selected = st.sidebar.selectbox(
            "Search Results",
            matches,
            format_func=lambda row: f"{row['phase_label']} / {row['topic_label']}",
        )
        selected_phase = selected["phase"]
        selected_topic = selected["topic"]
    else:
        selected_phase = st.sidebar.selectbox("Phase", phases, format_func=clean_name)
        selected_topic = st.sidebar.selectbox("Topic", get_topics(selected_phase), format_func=clean_name)

    topic_dir = os.path.join(BASE_DIR, selected_phase, selected_topic)
    topic_label = clean_name(selected_topic)
    phase_label = clean_name(selected_phase)

    st.markdown(f"<div class='small-label'>{phase_label}</div>", unsafe_allow_html=True)
    st.title(topic_label)

    if st.button("Bookmark Topic"):
        st.session_state.setdefault("bookmarks", set()).add(f"{selected_phase}/{selected_topic}")
        st.success("Bookmarked for review.")

    theory = read_text(os.path.join(topic_dir, "theory.md"))
    practice = read_text(os.path.join(topic_dir, "practice.py"))
    exercises = read_text(os.path.join(topic_dir, "exercises.md"))
    quiz = read_json(os.path.join(topic_dir, "quiz.json"))
    interview = read_text(os.path.join(topic_dir, "interview_questions.md"))
    project = read_text(os.path.join(topic_dir, "mini_project.md"))
    notes = read_text(os.path.join(topic_dir, "notes.md"))
    notebook = read_json(os.path.join(topic_dir, "notebook.ipynb"))

    tabs = st.tabs(
        [
            "📘 Theory",
            "💻 Code Practice",
            "📝 Exercises",
            "🧠 Quiz",
            "💼 Interview Prep",
            "🚀 Mini Project",
            "📒 Notes",
            "📓 Notebook",
        ]
    )

    with tabs[0]:
        st.markdown(theory or "Theory is being prepared.")
        if theory:
            st.download_button("Export Theory as Markdown", theory, file_name=f"{selected_topic}_theory.md")

    with tabs[1]:
        st.code(practice or "# Practice file missing", language="python")
        with st.expander("Run lightweight practice code"):
            editable = st.text_area("Practice sandbox", value=practice or "", height=260)
            if st.button("Execute Practice"):
                output = StringIO()
                try:
                    namespace = {"__name__": "__main__"}
                    import contextlib

                    with contextlib.redirect_stdout(output):
                        exec(editable, namespace)
                    st.success("Execution completed.")
                    st.code(output.getvalue() or "No output.", language="text")
                except Exception as exc:
                    st.error(f"Execution failed: {exc}")

    with tabs[2]:
        st.markdown(exercises or "Exercises are being prepared.")

    with tabs[3]:
        if not quiz:
            st.info("Quiz is being prepared.")
        else:
            score = 0
            for idx, item in enumerate(quiz.get("questions", []), start=1):
                answer = st.radio(
                    item["question"],
                    item["options"],
                    key=f"{selected_phase}-{selected_topic}-{idx}",
                )
                if item["options"].index(answer) == item["answer"]:
                    score += 1
            if st.button("Check Quiz"):
                st.success(f"Score: {score}/{len(quiz.get('questions', []))}")

    with tabs[4]:
        st.markdown(interview or "Interview prep is being prepared.")

    with tabs[5]:
        st.markdown(project or "Mini project is being prepared.")

    with tabs[6]:
        st.markdown(notes or "Notes file is empty.")
        st.text_area("Personal AI Notes", placeholder="Write your own notes here...", height=220)
        st.download_button(
            "Download AI-Generated Notes Template",
            notes or f"# Notes: {topic_label}\n",
            file_name=f"{selected_topic}_notes.md",
        )

    with tabs[7]:
        if not notebook:
            st.info("Notebook preview unavailable.")
        else:
            st.json({"cells": len(notebook.get("cells", [])), "kernel": notebook.get("metadata", {}).get("kernelspec", {})})
            st.download_button(
                "Download Notebook",
                json.dumps(notebook, indent=2),
                file_name=f"{selected_topic}.ipynb",
                mime="application/x-ipynb+json",
            )


def render_playground() -> None:
    st.title("AI Playground")
    st.markdown("<div class='callout'>Upload a dataset, inspect it, choose a target, and run a lightweight model-training demo.</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    if uploaded is None:
        demo = pd.DataFrame(
            {
                "feature_a": np.linspace(0, 10, 120),
                "feature_b": np.random.default_rng(42).normal(5, 2, 120),
                "target": np.random.default_rng(7).integers(0, 2, 120),
            }
        )
        st.caption("Using a demo dataset until you upload a CSV.")
        df = demo
    else:
        df = pd.read_csv(uploaded)

    st.dataframe(df.head(50), use_container_width=True)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) >= 2:
        x_axis = st.selectbox("X axis", numeric_cols)
        y_axis = st.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols) - 1))
        st.plotly_chart(px.scatter(df, x=x_axis, y=y_axis, template="plotly_dark"), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        architecture = st.selectbox("Architecture", ["MLP", "CNN", "Transformer", "RAG Pipeline"])
    with col2:
        learning_rate = st.slider("Learning rate", 0.0001, 0.1, 0.001, format="%.4f")
    with col3:
        epochs = st.slider("Epochs", 3, 50, 10)

    if st.button("Run Training Demo", type="primary"):
        epoch_range = np.arange(1, epochs + 1)
        loss = np.exp(-epoch_range / max(epochs / 3, 1)) + np.random.default_rng(3).normal(0, 0.015, epochs)
        acc = 1 - loss / max(loss.max(), 1)
        metrics = pd.DataFrame({"epoch": epoch_range, "loss": loss, "accuracy": acc.clip(0, 1)})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=metrics["epoch"], y=metrics["loss"], name="loss"))
        fig.add_trace(go.Scatter(x=metrics["epoch"], y=metrics["accuracy"], name="accuracy"))
        fig.update_layout(template="plotly_dark", title=f"{architecture} training simulation | lr={learning_rate}")
        st.plotly_chart(fig, use_container_width=True)
        st.success("Training demo completed. For real training, connect this scaffold to PyTorch or TensorFlow modules.")


def render_research_mode() -> None:
    st.title("Research Paper Explorer")
    st.markdown("Use this section to learn how to read papers, inspect architectures, reproduce experiments, and turn research into projects.")
    phase = "Phase_22_Research_Papers"
    for topic in get_topics(phase):
        with st.expander(clean_name(topic)):
            st.markdown(read_text(os.path.join(BASE_DIR, phase, topic, "theory.md")) or "")


def render_interview_prep() -> None:
    st.title("FAANG AI Interview Preparation")
    phase = "Phase_24_Interview_Preparation"
    topic = st.selectbox("Interview Track", get_topics(phase), format_func=clean_name)
    topic_dir = os.path.join(BASE_DIR, phase, topic)
    st.markdown(read_text(os.path.join(topic_dir, "interview_questions.md")) or "")
    st.divider()
    st.markdown(read_text(os.path.join(topic_dir, "quiz.json")) or "")


def render_mentor() -> None:
    st.title("AI Chatbot Mentor")
    question = st.text_area("Ask your mentor", placeholder="How do I understand backpropagation visually?")
    if st.button("Get Mentor Guidance"):
        if not question.strip():
            st.warning("Ask a question first.")
            return
        st.markdown(
            f"""
            <div class='callout'>
            <b>Mentor response:</b><br>
            Start with intuition, then shapes, then math. For your question about
            <b>{question[:80]}</b>, write a tiny example, draw the tensor flow,
            and verify one forward pass before thinking about optimization.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_progress() -> None:
    st.title("Progress, Achievements, and Bookmarks")
    df = phase_progress()
    st.dataframe(df, use_container_width=True)
    st.plotly_chart(px.line(df, x="Phase", y="Completion", markers=True, template="plotly_dark"), use_container_width=True)

    st.subheader("Achievement Badges")
    badges = ["Tensor Starter", "Gradient Explorer", "CNN Builder", "Transformer Reader", "RAG Engineer", "Production AI"]
    st.markdown(" ".join(f"<span class='topic-pill'>{badge}</span>" for badge in badges), unsafe_allow_html=True)

    st.subheader("Bookmarks")
    bookmarks = sorted(st.session_state.get("bookmarks", set()))
    if bookmarks:
        for bookmark in bookmarks:
            st.write(bookmark)
    else:
        st.caption("No bookmarks yet.")


def main() -> None:
    st.session_state.setdefault("bookmarks", set())

    with st.sidebar:
        st.markdown("## 🧠 DL Mastery")
        st.caption("Premium AI Engineering Platform")
        theme = st.radio("Theme", ["Dark", "Light"], horizontal=True)
        inject_css(theme)
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "Home Dashboard",
                "Course Modules",
                "AI Playground",
                "Research Mode",
                "Interview Prep",
                "AI Mentor",
                "Progress",
            ],
        )
        st.divider()
        gpu = gpu_status()
        st.metric("GPU", "Available" if gpu["available"] else "Not detected")
        st.caption(f"{gpu['name']} | {gpu['memory']}")

    if page == "Home Dashboard":
        render_home()
    elif page == "Course Modules":
        render_course_modules()
    elif page == "AI Playground":
        render_playground()
    elif page == "Research Mode":
        render_research_mode()
    elif page == "Interview Prep":
        render_interview_prep()
    elif page == "AI Mentor":
        render_mentor()
    else:
        render_progress()


if __name__ == "__main__":
    main()
