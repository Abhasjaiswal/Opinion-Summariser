import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import run_pipeline
from src.aspects import CATEGORY_LEXICONS

st.set_page_config(
    page_title="Opinion Summarizer",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Automatic Opinion Summarizer")
st.markdown("Analyze customer reviews to extract **positive/negative summaries** and **aspect-level sentiment**.")

st.sidebar.header("⚙️ Settings")

category = st.sidebar.selectbox(
    "Product Category",
    list(CATEGORY_LEXICONS.keys()) + ["Custom"],
    index=0,
)

input_mode = st.sidebar.radio(
    "Data Source",
    ["Use sample dataset", "Upload CSV", "Paste reviews"],
)

confidence_threshold = st.sidebar.slider(
    "Classification threshold (below → NEUTRAL)",
    min_value=0.50,
    max_value=0.95,
    value=0.60,
    step=0.05,
)

summary_confidence = st.sidebar.slider(
    "Summary confidence (min for summary input)",
    min_value=0.60,
    max_value=0.95,
    value=0.85,
    step=0.05,
)

analyze_btn = st.sidebar.button("🔍 Analyze Reviews", type="primary", use_container_width=True)

reviews = None
error_msg = None

if input_mode == "Use sample dataset":
    sample_path = os.path.join(os.path.dirname(__file__), "data", "sample_reviews.csv")
    if os.path.exists(sample_path):
        try:
            df = pd.read_csv(sample_path)
            if "review_text" not in df.columns:
                error_msg = "Sample CSV must have a 'review_text' column."
            else:
                reviews = df["review_text"].dropna().astype(str).tolist()
                st.sidebar.success(f"Loaded {len(reviews)} sample reviews")
        except Exception as e:
            error_msg = f"Error reading sample file: {e}"
    else:
        error_msg = "Sample dataset not found. Place `sample_reviews.csv` in the `data/` folder."

elif input_mode == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if "review_text" not in df.columns:
                error_msg = f"CSV must have a 'review_text' column. Found: {list(df.columns)}"
            else:
                reviews = df["review_text"].dropna().astype(str).tolist()
                st.sidebar.success(f"Loaded {len(reviews)} reviews from upload")
        except Exception as e:
            error_msg = f"Error reading CSV: {e}"

elif input_mode == "Paste reviews":
    pasted = st.sidebar.text_area(
        "Paste reviews (one per line)",
        height=200,
        placeholder="Great case, fits perfectly!\nThe case broke after a week.\nDecent value for the price."
    )
    if pasted.strip():
        reviews = [line.strip() for line in pasted.strip().split("\n") if line.strip()]
        st.sidebar.info(f"Parsed {len(reviews)} reviews")

if error_msg:
    st.error(error_msg)

if analyze_btn:
    if not reviews:
        st.warning("Please provide reviews to analyze.")
    else:
        with st.spinner("Analyzing reviews... This may take a minute on first run (downloading models)."):
            result = run_pipeline(
                reviews,
                confidence_threshold=confidence_threshold,
                summary_confidence=summary_confidence,
                model_key="roberta-3class",
                category=category,
            )

        st.markdown("---")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("📝 Total Reviews", result["n_reviews"])
        col2.metric("📄 Total Sentences", result["n_sentences"])
        col3.metric("👍 Positive", f"{result['overall']['positive_pct']}%")
        col4.metric("👎 Negative", f"{result['overall']['negative_pct']}%")
        col5.metric("😐 Neutral", f"{result['overall']['neutral_pct']}%")

        st.markdown("---")
        st.subheader("Opinion Summaries")
        sum_col1, sum_col2 = st.columns(2)

        with sum_col1:
            st.markdown(
                f"""<div style="background-color: #d4edda; padding: 20px;
                border-radius: 10px; border-left: 5px solid #28a745;">
                <h4 style="color: #155724;">✅ Positive Summary</h4>
                <p style="color: #155724;">{result['positive_summary']}</p>
                </div>""",
                unsafe_allow_html=True,
            )

        with sum_col2:
            st.markdown(
                f"""<div style="background-color: #f8d7da; padding: 20px;
                border-radius: 10px; border-left: 5px solid #dc3545;">
                <h4 style="color: #721c24;">❌ Negative Summary</h4>
                <p style="color: #721c24;">{result['negative_summary']}</p>
                </div>""",
                unsafe_allow_html=True,
            )

        if not result["aspects"].empty:
            st.markdown("---")
            st.subheader(f"📊 Aspect Sentiment Breakdown ({category})")

            aspects_df = result["aspects"]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Positive",
                x=aspects_df["aspect"],
                y=aspects_df["positive"],
                marker_color="#28a745",
            ))
            fig.add_trace(go.Bar(
                name="Negative",
                x=aspects_df["aspect"],
                y=aspects_df["negative"],
                marker_color="#dc3545",
            ))

            fig.update_layout(
                barmode="stack",
                xaxis_title="Aspect",
                yaxis_title="Number of Mentions",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(t=40),
                height=400,
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("📋 Aspect Details")
            display_df = aspects_df.copy()
            col_map = {
                "aspect": "Aspect",
                "mentions": "Mentions",
                "positive": "Positive",
                "negative": "Negative",
                "neutral": "Neutral",
                "pct_positive": "% Pos (excl. neutral)",
                "net_sentiment": "Net Sentiment",
            }
            display_df = display_df.rename(columns={k: v for k, v in col_map.items() if k in display_df.columns})
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("💬 Example Sentences by Aspect")
            for aspect in aspects_df["aspect"].tolist():
                if aspect in result["aspect_examples"]:
                    ex = result["aspect_examples"][aspect]
                    with st.expander(f"🔹 {aspect.capitalize()}"):
                        if ex.get("pos"):
                            st.markdown(f"**👍 Positive:** {ex['pos']}")
                        else:
                            st.markdown("**👍 Positive:** _No positive examples_")
                        if ex.get("neg"):
                            st.markdown(f"**👎 Negative:** {ex['neg']}")
                        else:
                            st.markdown("**👎 Negative:** _No negative examples_")

            deep = result.get("aspect_deep_summaries", {})
            if deep.get("top_positive") or deep.get("top_negative"):
                st.markdown("---")
                st.subheader("🔍 Top & Bottom Aspect Summaries")
                deep_col1, deep_col2 = st.columns(2)
                with deep_col1:
                    st.markdown("#### ✅ Top Positive Aspects")
                    for aspect, summary in deep.get("top_positive", []):
                        with st.expander(f"👍 {aspect.capitalize()}"):
                            st.write(summary)
                with deep_col2:
                    st.markdown("#### ❌ Top Negative Aspects")
                    for aspect, summary in deep.get("top_negative", []):
                        with st.expander(f"👎 {aspect.capitalize()}"):
                            st.write(summary)

        with st.expander("🔬 Show raw sentence-level predictions"):
            display_sent_df = result["sentences_df"][
                ["sentence", "label", "confidence"]
            ].copy()
            display_sent_df.columns = ["Sentence", "Label", "Confidence"]
            st.dataframe(display_sent_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        report_lines = [
            "# Opinion Summarization Report\n",
            f"**Product Category:** {category}",
            f"**Reviews analyzed:** {result['n_reviews']}",
            f"**Sentences extracted:** {result['n_sentences']}",
            f"**Positive:** {result['overall']['positive_pct']}%",
            f"**Negative:** {result['overall']['negative_pct']}%",
            f"**Neutral:** {result['overall']['neutral_pct']}%\n",
            "## Positive Summary",
            result["positive_summary"] + "\n",
            "## Negative Summary",
            result["negative_summary"] + "\n",
        ]

        if not result["aspects"].empty:
            report_lines.append("## Aspect Breakdown\n")
            report_lines.append(result["aspects"].to_markdown(index=False))
            report_lines.append("")

        if result["aspect_examples"]:
            report_lines.append("\n## Aspect Examples\n")
            for aspect, ex in result["aspect_examples"].items():
                report_lines.append(f"### {aspect.capitalize()}")
                if ex.get("pos"):
                    report_lines.append(f"- **Positive:** {ex['pos']}")
                if ex.get("neg"):
                    report_lines.append(f"- **Negative:** {ex['neg']}")
                report_lines.append("")

        report_text = "\n".join(report_lines)

        st.download_button(
            label="📥 Download Full Report (Markdown)",
            data=report_text,
            file_name="opinion_report.md",
            mime="text/markdown",
        )

else:

    st.info(
        "👈 Choose a product category and data source from the sidebar, then click **Analyze Reviews** to begin."
    )

    st.markdown("### How it works")
    st.markdown("""
    1. **Preprocessing** — Reviews are cleaned and split into sentences
    2. **Sentiment Analysis** — Each sentence is classified using RoBERTa (3-class: positive/neutral/negative)
    3. **Aspect Extraction** — Category-specific features are identified using a configurable lexicon
    4. **Summarization** — High-confidence representative sentences are summarized using BART
    """)

    st.markdown("### Supported Categories")
    for cat in CATEGORY_LEXICONS:
        aspects = ", ".join(CATEGORY_LEXICONS[cat].keys())
        st.markdown(f"- **{cat}:** {aspects}")
