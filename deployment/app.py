import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os
import sys

# --- Add project root to Python path ---
# This allows us to import from 'vector_db_manager' as if we were running from the root.
# It assumes the 'deployment' folder is at the root of your project.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# --- Import your custom VectorDatabase class ---
from vector_db_manager.core.vector_db import VectorDatabase

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Legal RAG Chatbot",
    page_icon="⚖️",
    layout="wide",
)

# --- CONFIGURATION ---
# !!! IMPORTANT !!!
# CHANGE THESE VALUES TO MATCH YOUR PROJECT
HF_MODEL_ID = "YOUR_HF_USERNAME/YOUR_FINETUNED_MODEL_NAME"
# The path to the DB is now relative to the project root, not the app.py file
CHROMA_DB_PATH = "./data/vector_db" 
# Set use_reranking to True if you want to use the cross-encoder in your Space
USE_RERANKING = True 

# --- MODEL & TOKENIZER LOADING ---
@st.cache_resource
def load_model_and_tokenizer():
    """Load the quantized LLM and tokenizer from Hugging Face."""
    st.write(f"Loading model: {HF_MODEL_ID}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    st.success("LLM and tokenizer loaded successfully!")
    return model, tokenizer

# --- RETRIEVER LOADING (using your custom class) ---
@st.cache_resource
def get_retriever():
    """Instantiate your custom VectorDatabase class."""
    st.write("Loading vector database with reranker...")
    # We pass the path and tell it whether to use the reranker
    vector_db = VectorDatabase(
        persist_directory=CHROMA_DB_PATH,
        use_reranking=USE_RERANKING
    )
    st.success("Vector database loaded successfully!")
    return vector_db

# --- HELPER FUNCTIONS ---
def retrieve_context(query, vector_db):
    """Retrieve context using the query method of your VectorDatabase class."""
    # Your class handles reranking internally based on its initialization
    retrieved_results = vector_db.query(query=query)
    
    # Format the results into a single context string
    context = "\n\n".join([result['text'] for result in retrieved_results])
    return context

def format_prompt(context, question):
    """Format the prompt for the model."""
    return f"""### Context:
{context}

### Human:
{question}

Use the given context if useful, otherwise answer the question based on your knowledge."""

def generate_response(prompt, model, tokenizer):
    """Generate a response from the model."""
    messages = [{"role": "user", "content": prompt}]
    model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(
            model_inputs, max_new_tokens=1024, do_sample=True, temperature=0.1, top_p=0.95
        )
    response_ids = generated_ids[0][len(model_inputs[0]):]
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response

# --- STREAMLIT UI ---
st.title("⚖️ Legal RAG Chatbot")
st.markdown("This chatbot uses a fine-tuned Mistral-8B model with Cross-Encoder reranking to answer legal questions.")

with st.spinner("Loading all AI components... This may take a moment on startup."):
    model, tokenizer = load_model_and_tokenizer()
    vector_db_retriever = get_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_question := st.chat_input("Ask your legal question here..."):
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, reranking, and generating answer..."):
            retrieved_context = retrieve_context(user_question, vector_db_retriever)
            final_prompt = format_prompt(retrieved_context, user_question)
            response = generate_response(final_prompt, model, tokenizer)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})