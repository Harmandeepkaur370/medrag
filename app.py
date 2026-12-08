import json
import os

import streamlit as st
import plotly.graph_objects as go

import rag
from backend.database.migrations import init_db
from backend.services import (
    session_service,
    question_service,
    answer_service,
    document_service,
    configuration_service,
    evaluation_service,
    analytics_service,
    rag_service
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MedRAG | Medical AI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CONFIGURATION
# ============================================================

EVALUATION_RESULTS_PATH = "data/evaluation_results.json"

FAISS_VECTOR_COUNT = 34663
TOP_K = 5
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
AI_MODEL_NAME = "GPT-OSS"

ACCENT = "#52C4BB"
SURFACE = "#171C20"
BORDER = "#242B30"
INK_MUTED = "#8B959B"


# ============================================================
# FONTS
# ============================================================

st.markdown(
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
    'family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&'
    'family=Work+Sans:wght@400;500;600;700&'
    'family=IBM+Plex+Mono:wght@400;500;600&display=swap">',
    unsafe_allow_html=True
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       TYPOGRAPHY
       ======================================================== */

    html, body, [class*="css"] {
        font-family: 'Work Sans', -apple-system, BlinkMacSystemFont,
            'Segoe UI', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Fraunces', Georgia, serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }

    div[data-testid="stMetricValue"],
    code, pre, .mono {
        font-family: 'IBM Plex Mono', 'SF Mono', Consolas, monospace !important;
        font-variant-numeric: tabular-nums;
    }


    /* ========================================================
       GLOBAL APPLICATION
       ======================================================== */

    .stApp {
        background: #12161A;
    }

    .main {
        padding-top: 1rem;
    }


    /* ========================================================
       SIDEBAR
       ======================================================== */

    section[data-testid="stSidebar"] {
        background: #0F1215;
        border-right: 1px solid #22282D;
    }

    section[data-testid="stSidebar"] h1 {
        font-size: 22px !important;
    }

    section[data-testid="stSidebar"] h3 {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 11px !important;
        font-weight: 500 !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6E787D !important;
    }


    /* ========================================================
       STATUS PILL
       ======================================================== */

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        letter-spacing: 0.02em;
        color: #5FC98A;
        background: #16241F;
        border: 1px solid #1E3329;
        padding: 6px 12px;
        border-radius: 999px;
        margin-bottom: 4px;
    }

    .status-pill .dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #5FC98A;
    }


    /* ========================================================
       METRIC CONTAINERS
       ======================================================== */

    div[data-testid="stMetric"] {
        background: #171C20;
        border: 1px solid #242B30;
        border-radius: 10px;
        padding: 16px 18px;
    }

    div[data-testid="stMetric"] label {
        color: #6E787D !important;
        font-size: 11px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    div[data-testid="stMetricValue"] {
        color: #E9EDED !important;
        font-size: 24px !important;
        font-weight: 500 !important;
    }

    div[data-testid="stMetricDelta"] {
        font-size: 12px;
    }


    /* ========================================================
       BUTTONS
       ======================================================== */

    .stButton > button {
        border-radius: 8px;
        min-height: 44px;
        font-weight: 600;
        font-family: 'Work Sans', sans-serif;
        border: 1px solid #242B30;
    }

    .stButton > button[kind="primary"] {
        background: #52C4BB;
        color: #06201E;
        border: none;
    }


    /* ========================================================
       INPUT
       ======================================================== */

    textarea, input {
        border-radius: 8px !important;
        background: #171C20 !important;
        border: 1px solid #242B30 !important;
    }


    /* ========================================================
       EXPANDERS
       ======================================================== */

    div[data-testid="stExpander"] {
        border: 1px solid #242B30;
        border-radius: 10px;
        background: #171C20;
    }


    /* ========================================================
       ALERTS
       ======================================================== */

    div[data-testid="stAlert"] {
        border-radius: 8px;
        padding: 10px 14px;
    }


    /* ========================================================
       SECTION SUBTITLE
       ======================================================== */

    .section-subtitle {
        color: #8B959B;
        font-size: 14px;
        margin-bottom: 18px;
    }


    /* ========================================================
       PIPELINE STEPS
       ======================================================== */

    .pipeline-card {
        background: #171C20;
        border: 1px solid #242B30;
        border-radius: 10px;
        padding: 18px 16px;
        min-height: 140px;
    }

    .pipeline-step {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        color: #52C4BB;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }

    .pipeline-title {
        font-family: 'Fraunces', Georgia, serif;
        font-weight: 600;
        font-size: 16px;
        color: #E9EDED;
    }

    .pipeline-description {
        color: #8B959B;
        font-size: 12.5px;
        line-height: 1.5;
        margin-top: 6px;
    }


    /* ========================================================
       DISCLAIMER
       ======================================================== */

    .disclaimer-box {
        border: 1px solid #3A2E15;
        border-radius: 10px;
        padding: 16px 18px;
        margin-top: 30px;
        color: #C9B27E;
        font-size: 13.5px;
        line-height: 1.55;
    }

    .disclaimer-box strong {
        color: #E0A94A;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# BACKEND BOOTSTRAP
# ============================================================
# Runs once per server process (st.cache_resource), not on every
# Streamlit rerun - importing 34,663 documents or writing a new
# configuration snapshot on every button click would be wasteful
# and would flood system_configuration with near-duplicate rows.
# ============================================================

@st.cache_resource
def bootstrap_backend():

    init_db()

    if document_service.count_documents() == 0:
        document_service.import_documents()

    evaluation_service.import_evaluation_json(
        EVALUATION_RESULTS_PATH
    )

    configuration_service.refresh_configuration(
        embedding_model=rag.EMBEDDING_MODEL,
        llm_provider="Groq",
        llm_model=rag.GROQ_MODEL,
        vector_database=type(rag.index).__name__,
        top_k=rag.TOP_K,
        document_count=rag.index.ntotal,
        index_path=rag.INDEX_PATH
    )

    return True


bootstrap_backend()


# ============================================================
# SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "backend_session" not in st.session_state:
    st.session_state.backend_session = session_service.create_session()


# ============================================================
# HELPER FUNCTION
# LOAD EVALUATION RESULTS
# ============================================================

def load_evaluation_results():

    if not os.path.exists(
        EVALUATION_RESULTS_PATH
    ):
        return None

    try:

        with open(
            EVALUATION_RESULTS_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        return data

    except Exception:

        return None


# ============================================================
# HELPER FUNCTION
# GET METRIC
# ============================================================

def get_metric(
    data,
    *keys,
    default=None
):

    if not data:
        return default

    for key in keys:

        if key in data:
            return data[key]

    return default


# ============================================================
# HELPER FUNCTION
# STYLE A PLOTLY FIGURE TO MATCH THE APP THEME
# ============================================================

def style_figure(fig, height=400, yaxis_title=None, xaxis_title=None):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Work Sans, sans-serif",
            color="#8B959B",
            size=12
        ),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(l=40, r=20, t=20, b=40)
    )

    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(showgrid=True, gridcolor=BORDER, zeroline=False)

    return fig


# ============================================================
# LOAD EVALUATION DATA
# ============================================================

evaluation_data = load_evaluation_results()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # --------------------------------------------------------
    # BRAND
    # --------------------------------------------------------

    st.markdown("# MedRAG")

    st.caption(
        "Medical AI Knowledge Assistant"
    )

    st.divider()


    # --------------------------------------------------------
    # NAVIGATION
    # --------------------------------------------------------

    st.subheader("Navigation")

    page = st.radio(
        "Navigate",
        [
            "Medical Assistant",
            "History",
            "Performance",
            "How It Works",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()


    # --------------------------------------------------------
    # SYSTEM STATUS
    # --------------------------------------------------------

    st.subheader("System")

    st.markdown(
        '<span class="status-pill"><span class="dot"></span>'
        "System online</span>",
        unsafe_allow_html=True
    )

    st.caption(
        f"FAISS: {FAISS_VECTOR_COUNT:,} vectors"
    )

    st.caption(
        f"Retrieval: Top-{TOP_K}"
    )

    st.caption(
        f"Embedding: {EMBEDDING_MODEL_NAME}"
    )

    st.caption(
        f"LLM: {AI_MODEL_NAME}"
    )

    st.divider()


    # --------------------------------------------------------
    # CLEAR CONVERSATION
    # --------------------------------------------------------

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.chat_history = []

        st.rerun()


# ============================================================
# MAIN HEADER
# ============================================================

st.title(
    "Medical Intelligence Assistant"
)

st.caption(
    "Retrieval-Augmented Generation for grounded "
    "medical knowledge discovery."
)

st.markdown(
    '<span class="status-pill"><span class="dot"></span>'
    "System online — FAISS retrieval + Sentence Transformer + Groq LLM"
    "</span>",
    unsafe_allow_html=True
)


# ============================================================
# ============================================================
# MEDICAL ASSISTANT PAGE
# ============================================================
# ============================================================

if page == "Medical Assistant":

    st.header("Ask MedRAG")

    st.markdown(
        '<div class="section-subtitle">'
        "Ask a medical question and retrieve relevant information "
        "from the medical knowledge base."
        "</div>",
        unsafe_allow_html=True
    )


    # ========================================================
    # SYSTEM OVERVIEW METRICS
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Knowledge Vectors",
            f"{FAISS_VECTOR_COUNT:,}",
            help="Number of vectors stored in the FAISS index."
        )

    with col2:

        st.metric(
            "Retrieval",
            f"Top-{TOP_K}",
            help="Number of documents retrieved for each query."
        )

    with col3:

        st.metric(
            "Embedding Model",
            "MiniLM",
            help="Sentence Transformer used for semantic embeddings."
        )

    with col4:

        st.metric(
            "AI Model",
            AI_MODEL_NAME,
            help="Language model used to generate the final answer."
        )

    st.divider()


    # ========================================================
    # QUESTION INPUT
    # ========================================================

    st.subheader("Medical Question")

    question = st.text_area(
        "Medical Question",
        placeholder=(
            "Example:\n"
            "What are the symptoms of "
            "Punctate palmoplantar keratoderma type I?"
        ),
        height=120,
        label_visibility="collapsed"
    )

    ask_button = st.button(
        "Ask MedRAG",
        type="primary",
        use_container_width=True
    )


    # ========================================================
    # PROCESS QUESTION
    # ========================================================

    if ask_button:

        if not question.strip():

            st.warning(
                "Please enter a medical question."
            )

        else:

            with st.spinner(
                "Searching medical knowledge base "
                "and generating answer..."
            ):

                # Every question flows through rag_service, which
                # persists the question, retrieved sources, answer,
                # and performance metrics to the database as it goes
                # - see backend/services/rag_service.py for the
                # full validate -> retrieve -> generate -> store
                # pipeline.
                response = rag_service.ask_question(
                    question.strip(),
                    st.session_state.backend_session["id"]
                )

                st.session_state.chat_history.append(response)

                if response.status == "error":

                    st.error(
                        response.error_message
                        or "An error occurred while answering."
                    )


    # ========================================================
    # DISPLAY LATEST ANSWER
    # ========================================================

    if st.session_state.chat_history:

        latest = st.session_state.chat_history[-1]

        answer = latest.answer
        sources = latest.sources
        performance = latest.performance


        # ====================================================
        # AI ANSWER
        # ====================================================

        if latest.status != "error":

            st.divider()

            st.header("Answer")

            with st.container(border=True):

                st.markdown(answer)

                if performance:

                    st.caption(
                        f"Response time: "
                        f"{performance.total_time:.2f} seconds"
                    )


            # ================================================
            # RETRIEVED SOURCES
            # ================================================
            # Shown only when the answer actually rests on
            # retrieved evidence. For a "no evidence" answer
            # there are no sources, so this whole block stays
            # hidden: no scores, no links, no heading.

            if sources:

                st.header(
                    "Evidence & Retrieved Sources"
                )

                st.caption(
                    "These documents were retrieved from the "
                    "FAISS medical knowledge base and used as "
                    "evidence for the generated response."
                )

                for source in sources:

                    score = source.similarity_score


                    # ----------------------------------------
                    # SOURCE EXPANDER
                    # ----------------------------------------

                    with st.expander(
                        f"Source {source.retrieval_rank}   ·   "
                        f"Similarity {score:.4f}"
                    ):

                        col1, col2 = st.columns(2)

                        with col1:

                            st.metric(
                                "Similarity Score",
                                f"{score:.4f}"
                            )

                        with col2:

                            st.metric(
                                "Retrieval Rank",
                                f"#{source.retrieval_rank}"
                            )

                        st.progress(
                            min(
                                max(score, 0.0),
                                1.0
                            )
                        )


                        st.markdown(
                            "#### Original Question"
                        )

                        if source.original_question:

                            st.write(
                                source.original_question
                            )

                        else:

                            st.caption(
                                "No original question available."
                            )


                        st.markdown(
                            "#### Medical Information"
                        )

                        if source.medical_information:

                            st.write(
                                source.medical_information
                            )

                        else:

                            st.caption(
                                "No medical information available."
                            )


                        st.markdown(
                            "#### Source"
                        )

                        st.write(
                            source.source_name or "Unknown"
                        )


                        if source.source_url:

                            st.markdown(
                                f"[Open original source]"
                                f"({source.source_url})"
                            )


# ============================================================
# ============================================================
# HISTORY PAGE
# ============================================================
# ============================================================

elif page == "History":

    st.header("Conversation History")

    st.caption(
        "Every question, answer, and retrieved source is recorded "
        "in the database (data/medrag.db) as it happens."
    )

    search_term = st.text_input(
        "Search history",
        placeholder="Search previous questions...",
        label_visibility="collapsed"
    )

    if search_term.strip():

        history_questions = question_service.search_questions(
            search_term
        )

        st.caption(f"{len(history_questions)} match(es) across all sessions.")

    else:

        # Show every question ever asked, newest first, from all
        # sessions - not just the current session. list_recent reads
        # the whole questions table (archived records stay hidden).
        history_questions = question_service.list_recent(limit=100)

        st.caption(
            f"{len(history_questions)} question(s) across all sessions."
        )

    st.divider()

    if not history_questions:

        st.info("No conversation history yet — ask a question first.")

    else:

        for q in history_questions:

            record = answer_service.get_question_answer_record(q["id"])

            answer_row = record["answer"]
            source_rows = record["sources"]

            answer_preview = (
                (answer_row["answer_text"] or "")[:400]
                if answer_row else "(no answer recorded)"
            )

            with st.expander(
                f"{q['created_at'][:19]}   ·   {q['question_text']}"
            ):

                st.markdown("#### Question")
                st.write(q["question_text"])

                st.markdown("#### Answer")

                if answer_row and answer_row["answer_text"]:
                    st.write(answer_row["answer_text"])
                else:
                    st.caption(
                        f"Status: {q['status']} — no answer text stored."
                    )

                if answer_row:

                    st.caption(
                        f"Model: {answer_row['model_name'] or 'n/a'}"
                        f"   ·   Status: {answer_row['response_status']}"
                    )

                if source_rows:

                    st.markdown(
                        f"#### Sources ({len(source_rows)})"
                    )

                    for s in source_rows:

                        st.caption(
                            f"#{s['retrieval_rank']}  "
                            f"{s['source_name'] or 'Unknown'}  ·  "
                            f"similarity {s['similarity_score']:.4f}"
                        )

                if st.button(
                    "Archive this record",
                    key=f"archive_{q['id']}",
                    help=(
                        "Hides it from history. The record is kept "
                        "in the database and still counts in analytics."
                    )
                ):

                    question_service.archive_question(q["id"])

                    st.rerun()


# ============================================================
# ============================================================
# PERFORMANCE PAGE
# ============================================================
# ============================================================

elif page == "Performance":

    st.header("RAG Performance Dashboard")


    # ========================================================
    # LIVE USAGE (from the database - actual traffic, not eval)
    # ========================================================

    st.subheader("Live Usage")

    st.caption(
        "Aggregated from every real question asked through this app "
        "(data/medrag.db) — distinct from the retrieval evaluation "
        "below, which comes from running evaluation.py against a "
        "held-out sample, not live traffic."
    )

    overview = analytics_service.get_dashboard_overview()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Questions Asked", overview["total_questions"])

    with col2:
        st.metric("Sessions", overview["total_sessions"])

    with col3:

        avg_time = overview["average_response_time"]

        st.metric(
            "Avg Response Time",
            f"{avg_time:.2f}s" if avg_time is not None else "n/a"
        )

    with col4:
        st.metric("Documents Indexed", f"{overview['total_documents']:,}")

    if overview["total_questions"] > 0:

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Successful Answers", overview["successful_answers"])

        with col2:
            st.metric("Failed / No-Evidence", overview["failed_answers"])

    st.divider()

    st.caption(
        "Evaluation results generated by evaluation.py "
        "using your existing medical dataset and FAISS index."
    )


    # ========================================================
    # CHECK EVALUATION FILE
    # ========================================================

    if evaluation_data is None:

        st.warning(
            "Evaluation results are not available yet."
        )

        st.info(
            "Run the following command in your project terminal:"
        )

        st.code(
            "python3 evaluation.py",
            language="bash"
        )

        st.stop()


    # ========================================================
    # READ METRICS
    # ========================================================

    hit_at_1 = get_metric(
        evaluation_data,
        "hit_at_1",
        "hit_at_1_score",
        default=0
    )

    hit_at_3 = get_metric(
        evaluation_data,
        "hit_at_3",
        "hit_at_3_score",
        default=0
    )

    hit_at_5 = get_metric(
        evaluation_data,
        "hit_at_5",
        "hit_at_5_score",
        default=0
    )

    mrr = get_metric(
        evaluation_data,
        "mrr",
        "mrr_score",
        default=0
    )

    retrieval_time = get_metric(
        evaluation_data,
        "average_retrieval_time_ms",
        "average_retrieval_time",
        default=None
    )

    total_questions = get_metric(
        evaluation_data,
        "evaluation_questions",
        "total_questions",
        default=50
    )

    faiss_vectors = get_metric(
        evaluation_data,
        "faiss_vectors",
        "index_vectors",
        default=FAISS_VECTOR_COUNT
    )

    top_k = get_metric(
        evaluation_data,
        "top_k",
        default=TOP_K
    )


    # ========================================================
    # CONVERT VALUES
    # ========================================================

    try:

        hit_at_1 = float(hit_at_1)
        hit_at_3 = float(hit_at_3)
        hit_at_5 = float(hit_at_5)
        mrr = float(mrr)

    except Exception:

        hit_at_1 = 0
        hit_at_3 = 0
        hit_at_5 = 0
        mrr = 0


    # ========================================================
    # EVALUATION SUMMARY
    # ========================================================

    st.subheader("Retrieval Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Hit@1",
            f"{hit_at_1 * 100:.1f}%"
        )

    with col2:

        st.metric(
            "Hit@3",
            f"{hit_at_3 * 100:.1f}%"
        )

    with col3:

        st.metric(
            "Hit@5",
            f"{hit_at_5 * 100:.1f}%"
        )

    with col4:

        st.metric(
            "MRR",
            f"{mrr:.4f}"
        )


    st.divider()


    # ========================================================
    # BAR CHART — RETRIEVAL ACCURACY
    # ========================================================

    st.subheader("Retrieval Accuracy")

    st.caption(
        "Comparison of Hit@1, Hit@3, Hit@5 and MRR."
    )


    metric_names = [
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "MRR"
    ]

    metric_values = [
        hit_at_1 * 100,
        hit_at_3 * 100,
        hit_at_5 * 100,
        mrr * 100
    ]


    fig_accuracy = go.Figure()

    fig_accuracy.add_trace(
        go.Bar(
            x=metric_names,
            y=metric_values,
            marker_color=ACCENT,
            text=[
                f"{value:.1f}%"
                for value in metric_values
            ],
            textposition="outside",
            textfont=dict(color=INK_MUTED)
        )
    )

    style_figure(
        fig_accuracy,
        height=380,
        yaxis_title="Score (%)"
    )

    fig_accuracy.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig_accuracy,
        use_container_width=True
    )


    # ========================================================
    # BAR CHART — HIT@K
    # ========================================================

    st.subheader(
        "Retrieval Accuracy by Rank"
    )

    st.caption(
        "Percentage of queries where the relevant "
        "document was retrieved within the selected rank."
    )


    rank_names = [
        "Top-1",
        "Top-3",
        "Top-5"
    ]

    rank_values = [
        hit_at_1 * 100,
        hit_at_3 * 100,
        hit_at_5 * 100
    ]


    fig_rank = go.Figure()

    fig_rank.add_trace(
        go.Bar(
            x=rank_names,
            y=rank_values,
            marker_color=ACCENT,
            text=[
                f"{value:.1f}%"
                for value in rank_values
            ],
            textposition="outside",
            textfont=dict(color=INK_MUTED)
        )
    )

    style_figure(
        fig_rank,
        height=360,
        yaxis_title="Accuracy (%)",
        xaxis_title="Retrieval Depth"
    )

    fig_rank.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig_rank,
        use_container_width=True
    )


    # ========================================================
    # TOP-K SWEEP
    # ========================================================

    topk_sweep = get_metric(
        evaluation_data,
        "topk_sweep",
        default=None
    )

    if topk_sweep:

        st.subheader("Retrieval Accuracy vs. K")

        st.caption(
            "Hit@K measured directly (one FAISS search per question, "
            "sliced at each K) across a wider range of K than the "
            "headline metrics above. Shows how much retrieval improves "
            "as more documents are retrieved, and where it plateaus."
        )

        sweep_k_values = sorted(
            int(k) for k in topk_sweep.keys()
        )

        sweep_scores = [
            float(topk_sweep[str(k)]) * 100
            for k in sweep_k_values
        ]

        fig_sweep = go.Figure()

        fig_sweep.add_trace(
            go.Scatter(
                x=[f"K={k}" for k in sweep_k_values],
                y=sweep_scores,
                mode="lines+markers",
                marker=dict(size=8, color=ACCENT),
                line=dict(width=2, color=ACCENT)
            )
        )

        style_figure(
            fig_sweep,
            height=360,
            yaxis_title="Hit Rate (%)",
            xaxis_title="K (documents retrieved)"
        )

        fig_sweep.update_yaxes(range=[0, 100])

        st.plotly_chart(
            fig_sweep,
            use_container_width=True
        )


    st.divider()


    # ========================================================
    # EVALUATION CONFIGURATION
    # ========================================================

    st.subheader(
        "Evaluation Configuration"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Evaluation Questions",
            str(total_questions)
        )

    with col2:

        st.metric(
            "FAISS Vectors",
            f"{int(faiss_vectors):,}"
        )

    with col3:

        st.metric(
            "Top-K",
            str(top_k)
        )


    # ========================================================
    # RETRIEVAL PERFORMANCE
    # ========================================================

    st.subheader(
        "System Performance"
    )

    if retrieval_time is not None:

        try:

            retrieval_time = float(
                retrieval_time
            )

            if retrieval_time < 1:

                retrieval_time_ms = (
                    retrieval_time * 1000
                )

            else:

                retrieval_time_ms = retrieval_time


            st.metric(
                "Average Retrieval Time",
                f"{retrieval_time_ms:.2f} ms"
            )

        except Exception:

            st.metric(
                "Average Retrieval Time",
                "Unavailable"
            )

    else:

        st.metric(
            "Average Retrieval Time",
            "Unavailable"
        )


    # ========================================================
    # SIMILARITY SCORE DISTRIBUTION
    # ========================================================

    similarity_scores = get_metric(
        evaluation_data,
        "similarity_scores_top1",
        default=None
    )

    if similarity_scores:

        st.divider()

        st.subheader("Similarity Score Distribution")

        st.caption(
            "Distribution of the top-1 FAISS similarity score across all "
            "evaluated questions. A tight, high distribution means the "
            "index consistently finds a close match; a wide or low "
            "distribution flags questions the knowledge base struggles with."
        )

        fig_box = go.Figure()

        fig_box.add_trace(
            go.Box(
                y=similarity_scores,
                name="Top-1 similarity",
                boxpoints="outliers",
                marker_color=ACCENT,
                line=dict(color=ACCENT)
            )
        )

        style_figure(
            fig_box,
            height=400,
            yaxis_title="Cosine Similarity"
        )

        fig_box.update_layout(showlegend=False)

        st.plotly_chart(
            fig_box,
            use_container_width=True
        )


    # ========================================================
    # GROUNDEDNESS (LLM-AS-JUDGE)
    # ========================================================

    groundedness_score = get_metric(
        evaluation_data,
        "groundedness_score",
        default=None
    )

    groundedness_samples = get_metric(
        evaluation_data,
        "groundedness_samples",
        default=[]
    )

    if groundedness_score is not None:

        st.divider()

        st.subheader("Answer Groundedness")

        st.info(
            "**Not clinical accuracy.** This is an LLM-as-judge score "
            "estimating whether the generated answer's claims are "
            "supported by the retrieved context — it is a proxy for "
            "groundedness, not a verification of medical correctness."
        )

        groundedness_sample_size = get_metric(
            evaluation_data,
            "groundedness_sample_size",
            default=len(groundedness_samples)
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Average Groundedness",
                f"{float(groundedness_score):.2f} / 5"
            )

        with col2:

            st.metric(
                "Judged Samples",
                str(groundedness_sample_size)
            )

        if groundedness_samples:

            score_counts = {
                score: 0
                for score in range(1, 6)
            }

            for sample in groundedness_samples:

                score = sample.get("groundedness_score")

                if score in score_counts:
                    score_counts[score] += 1

            fig_groundedness = go.Figure()

            fig_groundedness.add_trace(
                go.Bar(
                    x=[f"{s}/5" for s in score_counts.keys()],
                    y=list(score_counts.values()),
                    marker_color=ACCENT
                )
            )

            style_figure(
                fig_groundedness,
                height=340,
                yaxis_title="Number of Answers",
                xaxis_title="Score"
            )

            st.plotly_chart(
                fig_groundedness,
                use_container_width=True
            )

            with st.expander(
                "View judged question/answer samples"
            ):

                for sample in groundedness_samples:

                    score = sample.get("groundedness_score")

                    score_label = (
                        f"{score}/5" if score is not None else "N/A"
                    )

                    st.markdown(
                        f"**Q:** {sample.get('question', '')}  \n"
                        f"**Score:** {score_label}"
                    )

                    st.caption(
                        sample.get("answer", "")
                    )

                    st.divider()


    # ========================================================
    # PERFORMANCE INTERPRETATION
    # ========================================================

    st.divider()

    st.subheader(
        "Performance Interpretation"
    )


    with st.expander(
        "Hit@1 — First Result Accuracy"
    ):

        st.write(
            f"""
            Hit@1 is {hit_at_1 * 100:.1f}%.

            This means the relevant document was ranked
            first for approximately
            {hit_at_1 * 100:.1f}% of the evaluated questions.
            """
        )


    with st.expander(
        "Hit@3 — Top Three Retrieval Accuracy"
    ):

        st.write(
            f"""
            Hit@3 is {hit_at_3 * 100:.1f}%.

            This means the relevant document appeared
            somewhere within the top three retrieved
            documents for approximately
            {hit_at_3 * 100:.1f}% of the evaluated questions.
            """
        )


    with st.expander(
        "Hit@5 — Top Five Retrieval Accuracy"
    ):

        st.write(
            f"""
            Hit@5 is {hit_at_5 * 100:.1f}%.

            This means the relevant document appeared
            somewhere within the top five retrieved
            documents for approximately
            {hit_at_5 * 100:.1f}% of the evaluated questions.
            """
        )


    with st.expander(
        "MRR — Mean Reciprocal Rank"
    ):

        st.write(
            f"""
            MRR is {mrr:.4f}.

            MRR measures how highly the relevant document
            tends to appear in the retrieval ranking.

            Higher MRR indicates that relevant documents
            generally appear closer to the top.
            """
        )


    # ========================================================
    # RESULTS INFORMATION
    # ========================================================

    st.divider()

    st.caption(
        "Metrics are loaded from "
        "`data/evaluation_results.json`."
    )

    st.caption(
        "To update the dashboard, run "
        "`python3 evaluation.py` and refresh Streamlit."
    )


# ============================================================
# ============================================================
# HOW IT WORKS PAGE
# ============================================================
# ============================================================

elif page == "How It Works":

    st.header(
        "How MedRAG Works"
    )

    st.caption(
        "The system combines semantic retrieval with "
        "generative AI to produce grounded answers."
    )

    st.divider()


    # ========================================================
    # PIPELINE
    # ========================================================

    cols = st.columns(5)

    pipeline = [

        (
            "Question",
            "User enters a medical question."
        ),

        (
            "Embedding",
            "Question converted into a semantic vector."
        ),

        (
            "FAISS",
            "Vector similarity search finds relevant documents."
        ),

        (
            "Evidence",
            f"Top-{TOP_K} medical documents are retrieved."
        ),

        (
            "LLM",
            "Retrieved evidence is used to generate the answer."
        )

    ]


    for step_number, (col, item) in enumerate(
        zip(cols, pipeline),
        start=1
    ):

        title, description = item

        with col:

            st.markdown(
                f"""
                <div class="pipeline-card">

                    <div class="pipeline-step">
                        STEP {step_number:02d}
                    </div>

                    <div class="pipeline-title">
                        {title}
                    </div>

                    <div class="pipeline-description">
                        {description}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    st.divider()


    # ========================================================
    # ARCHITECTURE
    # ========================================================

    st.subheader(
        "MedRAG Architecture"
    )

    st.info(
        """
        User Question
        ↓
        Sentence Transformer
        ↓
        FAISS Similarity Search
        ↓
        Top-K Medical Documents
        ↓
        Groq LLM
        ↓
        Grounded Medical Answer
        """
    )


    # ========================================================
    # TECHNOLOGIES
    # ========================================================

    st.subheader(
        "Technology Stack"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            **Retrieval Layer**

            - FAISS
            - Sentence Transformers
            - all-MiniLM-L6-v2
            - NumPy
            - Medical JSON dataset
            """
        )

    with col2:

        st.markdown(
            """
            **Generation & Interface**

            - Python
            - Streamlit
            - Groq API
            - GPT-OSS
            - Retrieval-Augmented Generation
            """
        )


# ============================================================
# ============================================================
# ABOUT PAGE
# ============================================================
# ============================================================

elif page == "About":

    st.header(
        "About MedRAG"
    )

    st.write(
        """
        MedRAG is a Retrieval-Augmented Generation system
        designed for educational medical knowledge discovery.

        Instead of depending only on the language model's
        internal knowledge, MedRAG first searches a medical
        knowledge base using semantic vector similarity.

        The retrieved medical documents are then supplied
        as evidence to the language model before generating
        the final response.
        """
    )


    st.divider()


    st.subheader(
        "Project Features"
    )

    features = [

        "Semantic medical information retrieval",

        "FAISS vector similarity search",

        "Sentence Transformer embeddings",

        "Top-K evidence retrieval",

        "Groq-powered LLM generation",

        "Retrieved source transparency",

        "Response-time measurement",

        "Hit@1 / Hit@3 / Hit@5 evaluation",

        "Mean Reciprocal Rank (MRR)",

        "LLM-judged answer groundedness",

        "Interactive Streamlit dashboard"

    ]


    for feature in features:

        st.write(
            f"— {feature}"
        )


    st.divider()


    st.subheader(
        "Current System"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Knowledge Base",
            f"{FAISS_VECTOR_COUNT:,}"
        )

    with col2:

        st.metric(
            "Retrieval",
            f"Top-{TOP_K}"
        )

    with col3:

        st.metric(
            "Embedding",
            "MiniLM"
        )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="disclaimer-box">
    <strong>Educational use only.</strong> MedRAG is an educational
    information-retrieval system. It is not intended to diagnose, treat,
    cure, or prevent any disease and should not replace advice from a
    qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True
)
