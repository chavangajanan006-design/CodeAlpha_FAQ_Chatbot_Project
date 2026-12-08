
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Project title
st.title("🤖 AI FAQ Chatbot")
st.write("Ask me anything about Python, AI, and programming!")

# FAQ database
faqs = [
    {
        "question": "What is Python?",
        "answer": "Python is a popular, easy-to-learn programming language."
    },
    {
        "question": "What is Artificial Intelligence?",
        "answer": "Artificial Intelligence (AI) allows machines to perform tasks that normally require human intelligence."
    },
    {
        "question": "What is Machine Learning?",
        "answer": "Machine Learning is a branch of AI that helps computers learn from data."
    },
    {
        "question": "What is NLP?",
        "answer": "NLP stands for Natural Language Processing. It helps computers understand human language."
    },
    {
        "question": "What is a chatbot?",
        "answer": "A chatbot is a computer program that communicates with users through text or voice."
    },
    {
        "question": "What is Deep Learning?",
        "answer": "Deep Learning is a part of Machine Learning that uses neural networks."
    },
    {
        "question": "What is data science?",
        "answer": "Data Science uses data, statistics, and programming to find useful information."
    },
    {
        "question": "What is a database?",
        "answer": "A database is an organized collection of information stored electronically."
    },
    {
        "question": "What is HTML?",
        "answer": "HTML is a markup language used to create the structure of web pages."
    },
    {
        "question": "What is Java?",
        "answer": "Java is a popular object-oriented programming language."
    }
]

# Extract FAQ questions
questions = [faq["question"] for faq in faqs]

# Convert text into numerical vectors
vectorizer = TfidfVectorizer(
    stop_words="english"
)

question_vectors = vectorizer.fit_transform(questions)

# Find the best matching answer
def get_answer(user_question):
    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match = similarity.argmax()
    confidence = similarity[0][best_match]

    if confidence < 0.15:
        return "Sorry, I don't know the answer. Please ask another question."

    return faqs[best_match]["answer"]


# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    answer = get_answer(user_input)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()

# Sidebar information
with st.sidebar:
    st.header("About Project")
    st.write("AI-powered FAQ Chatbot")
    st.write("Technology: Python, NLP, Streamlit")
    st.write("Algorithm: TF-IDF and Cosine Similarity")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Available FAQs")
    for faq in faqs:
        st.write("• " + faq["question"])
