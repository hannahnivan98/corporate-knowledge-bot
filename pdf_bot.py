import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.llms import OpenAI

# 1. PROFESSIONAL BRANDING
st.set_page_config(page_title="Internal Knowledge Base", layout="wide")

# Sidebar for setup
with st.sidebar:
    st.header("Internal Access")
    api_key = st.text_input("Enter API Key", type="password")
    st.markdown("---")
    st.markdown("**Instructions:** Upload the Employee Handbook, SOPs, or Technical Manual here.")

# Main Layout
st.title("Corporate Knowledge Assistant")
st.markdown("Ask questions about company policies, procedures, or technical documentation.")

# 2. FILE UPLOADER
pdf = st.file_uploader("Upload Business Manual (PDF)", type="pdf")

if pdf is not None and api_key:
    # PROCESSING (Hidden from user)
    with st.spinner("Indexing document knowledge..."):
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
            
        # Split text (Optimized for technical manuals)
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=800, # Smaller chunks for better accuracy
            chunk_overlap=100,
            length_function=len
        )
        chunks = text_splitter.split_text(text)
        
        embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        knowledge_base = FAISS.from_texts(chunks, embeddings)

    # 3. THE BUSINESS INTERFACE
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_question = st.text_input("Search the manual (e.g., 'What is the refund policy?')")

    if user_question:
        docs = knowledge_base.similarity_search(user_question)
        
        # 4. THE "STRICT" BUSINESS PROMPT
        # We tell the AI to be professional and cite sources
        business_prompt = """
        You are a helpful Corporate Assistant. 
        Answer the user's question based ONLY on the context provided below.
        If the answer is not in the text, say "I cannot find that information in the official manual."
        Do not make up answers.
        
        Context:
        """
        
        # We combine the prompt with the question
        full_query = business_prompt + " Question: " + user_question
        
        llm = OpenAI(openai_api_key=api_key)
        chain = load_qa_chain(llm, chain_type="stuff")
        
        with st.spinner("Searching manual..."):
            response = chain.run(input_documents=docs, question=full_query)
        
        # 5. DISPLAY RESULTS
        st.success("Answer found in documentation:")
        st.write(response)
        
        # Show "Citations" (The text chunks it used)
        with st.expander("View Source Context (Verification)"):
            for i, doc in enumerate(docs):
                st.markdown(f"**Source Chunk {i+1}:**")
                st.caption(doc.page_content[:300] + "...") # Show first 300 chars

elif not api_key:
    st.info("Please enter your access key in the sidebar to begin.")