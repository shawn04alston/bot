# 🤖 AI Data Analysis Agent

Upload any CSV file and chat with your data in plain English. Powered by OpenAI GPT-3.5 and Streamlit.

## 🚀 Features
- Upload any CSV or use built-in sample data
- Auto-analysis with AI-generated insights
- Auto-generated charts (histograms, bar charts)
- Chat interface — ask any question about your data
- Remembers conversation history

## 🛠️ Tech Stack
`Python` `OpenAI API (GPT-3.5)` `pandas` `NumPy` `Matplotlib` `Seaborn` `Streamlit`

## ▶️ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app
streamlit run app.py
```

Open **http://localhost:8501** → enter your OpenAI API key → upload a CSV → start chatting!

## 🔑 Get a Free OpenAI API Key
1. Go to platform.openai.com
2. Sign up → API Keys → Create new key
3. Paste it in the app sidebar

## 💬 Example Questions
- "What is the average monthly charge?"
- "Which region has the highest revenue?"
- "Are there any outliers in the salary column?"
- "What are the top 3 insights from this data?"
- "How many customers are at high churn risk?"

## 📁 Project Structure
```
project4-ai-data-agent/
├── data/
│   ├── sales.csv         ← sample sales data
│   └── customers.csv     ← sample customer data
├── app.py                ← main Streamlit app
├── requirements.txt
└── README.md
```
