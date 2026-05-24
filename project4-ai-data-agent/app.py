"""
🤖 AI Data Analysis Agent
==========================
Upload any CSV and chat with it in plain English.
The AI agent automatically analyzes your data and answers questions.
Tools: Python, OpenAI API, pandas, Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os
from openai import OpenAI

st.set_page_config(page_title="AI Data Agent", page_icon="🤖", layout="wide")

st.title("🤖 AI Data Analysis Agent")
st.markdown("Upload any CSV file and **chat with your data** in plain English. The AI agent will analyze, summarize, and answer your questions automatically.")

# ── API Key ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    st.markdown("[Get a free API key →](https://platform.openai.com/api-keys)")
    st.markdown("---")
    st.markdown("**How to use:**")
    st.markdown("1. Enter your OpenAI API key")
    st.markdown("2. Upload a CSV file")
    st.markdown("3. Ask any question about your data")
    st.markdown("---")
    st.markdown("**Example questions:**")
    st.markdown("- What is the average salary?")
    st.markdown("- Which department has the most employees?")
    st.markdown("- Show me the top 5 customers by revenue")
    st.markdown("- Are there any outliers in the data?")
    st.markdown("- What are the key trends?")

if not api_key:
    st.info("👈 Enter your OpenAI API key in the sidebar to get started.")
    st.stop()

client = OpenAI(api_key=api_key)

# ── File Upload ───────────────────────────────────────────────────
st.subheader("📂 Upload Your Data")

# Use sample data or upload
col1, col2 = st.columns([2, 1])
with col1:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
with col2:
    st.markdown("**Or use sample data:**")
    sample = st.selectbox("", ["None", "Sales Data", "Customer Data"])

df = None
if uploaded:
    df = pd.read_csv(uploaded)
    st.success(f"✅ Loaded: {uploaded.name}")
elif sample == "Sales Data":
    df = pd.read_csv("data/sales.csv")
    st.success("✅ Loaded: sales.csv (sample)")
elif sample == "Customer Data":
    df = pd.read_csv("data/customers.csv")
    st.success("✅ Loaded: customers.csv (sample)")

if df is None:
    st.stop()

# ── Data Preview ──────────────────────────────────────────────────
st.subheader("📊 Data Preview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Missing Values", df.isnull().sum().sum())
c4.metric("Numeric Columns", len(df.select_dtypes(include=np.number).columns))

with st.expander("👀 View Data"):
    st.dataframe(df.head(50), use_container_width=True)

# ── Auto Summary ──────────────────────────────────────────────────
st.subheader("🔍 Auto Analysis")

if st.button("🚀 Run Auto Analysis", use_container_width=True):
    with st.spinner("AI is analyzing your data..."):

        # Build data summary for the AI
        summary = f"""
Dataset shape: {df.shape}
Columns: {list(df.columns)}
Data types: {df.dtypes.to_dict()}
Missing values: {df.isnull().sum().to_dict()}
Numeric summary:
{df.describe().to_string()}
First 5 rows:
{df.head().to_string()}
"""
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": """You are an expert data analyst. 
                Analyze the dataset summary and provide:
                1. A brief overview of what the dataset is about
                2. 3-5 key insights from the data
                3. Any data quality issues noticed
                4. 2-3 recommendations for further analysis
                Be concise, clear, and use bullet points. No code."""},
                {"role": "user", "content": f"Analyze this dataset:\n{summary}"}
            ],
            max_tokens=600
        )

        analysis = response.choices[0].message.content
        st.markdown("### 🧠 AI Insights")
        st.markdown(analysis)

        # Auto charts
        st.markdown("### 📈 Auto-Generated Charts")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()[:4]
        cat_cols = df.select_dtypes(include="object").columns.tolist()[:2]

        if num_cols:
            fig, axes = plt.subplots(1, min(len(num_cols), 3), figsize=(15, 4))
            if len(num_cols) == 1:
                axes = [axes]
            for i, col in enumerate(num_cols[:3]):
                axes[i].hist(df[col].dropna(), bins=20, color="steelblue", edgecolor="white")
                axes[i].set_title(f"Distribution: {col}")
                axes[i].grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig)

        if cat_cols:
            col = cat_cols[0]
            top = df[col].value_counts().head(8)
            fig2, ax2 = plt.subplots(figsize=(8, 3))
            ax2.bar(top.index, top.values, color="teal")
            ax2.set_title(f"Top values: {col}")
            plt.xticks(rotation=30)
            st.pyplot(fig2)

# ── Chat Interface ────────────────────────────────────────────────
st.markdown("---")
st.subheader("💬 Chat With Your Data")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask anything about your data..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Build context
            data_context = f"""
Dataset info:
- Shape: {df.shape}
- Columns: {list(df.columns)}
- Types: {df.dtypes.to_dict()}
- Statistics:
{df.describe().to_string()}
- Sample rows:
{df.head(10).to_string()}
- Missing values: {df.isnull().sum().to_dict()}
"""
            messages = [
                {"role": "system", "content": f"""You are a helpful data analyst assistant. 
                Answer questions about the dataset clearly and concisely.
                Use specific numbers and statistics from the data when possible.
                If asked to calculate something, do the math accurately.
                Here is the dataset context:
                {data_context}"""},
            ]
            # Add chat history
            for m in st.session_state.messages[-6:]:
                messages.append({"role": m["role"], "content": m["content"]})

            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=500
            )
            reply = response.choices[0].message.content
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

# Clear chat
if st.session_state.messages:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
