import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter  

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="AI CV HR Screening", layout="wide")
st.title("CV Screening System")

@st.cache_resource
def load_full_cvs():
    folder_path = r"D:\Task 6"
    loader = DirectoryLoader(folder_path, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    
    full_cvs = {}
    for doc in documents:
        source = doc.metadata["source"]
        if source not in full_cvs:
            full_cvs[source] = doc
        else:
            full_cvs[source].page_content += "\n" + doc.page_content

    final_docs = list(full_cvs.values())
    for doc in final_docs:
        doc.metadata["candidate"] = os.path.splitext(os.path.basename(doc.metadata["source"]))[0]
   
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "!", "?"]
    )
    
    split_docs = []
    for doc in final_docs:
        for i, chunk in enumerate(splitter.split_text(doc.page_content)):
            split_doc = doc.copy()  
            split_doc.page_content = chunk
            split_doc.metadata["chunk_index"] = i
            split_docs.append(split_doc)
            
    # st.write(f"Total number of chunks in the dataset: {len(split_docs)}")

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    vectorstore = FAISS.from_documents(split_docs, embeddings)  
    
    return vectorstore

vectorstore = load_full_cvs()

template = """You are a professional HR recruiter.

You are given candidate CVs below, each block belongs to one candidate.

Instructions:
- For each candidate, answer whether they match the criteria.
- If no candidate matches, say "No candidate matches the criteria."
- Make sure to answer with the people that fully satisfies the question and have the requirements
- Make sure that there is no made up positions before answering if its a made up correct it then answer due to the correction
- Answer in an organizable way due to the context and the question given
- Style the response as the uer mentioned if its mentioned
- If there are some candidates that don't satisfy don't mention them in your answer 

Context:
{context}

Question: {question}

Final HR Evaluation:"""

QA_CHAIN_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)
question = st.text_input("Enter your Question:")

if st.button("Evaluate Candidates") and question and vectorstore:
    with st.spinner("Analyzing all candidate CVs..."):

        results = vectorstore.similarity_search_with_relevance_scores(question, k=20)
        final_docs = [doc for doc, score in results if score >= 0.25]

        if not final_docs:
            st.warning("No candidates matched the criteria.")
        else:
            candidate_chunks = {}

            for doc in final_docs:
                candidate = doc.metadata.get("candidate", "Unknown")
                if candidate not in candidate_chunks:
                    candidate_chunks[candidate] = []
                candidate_chunks[candidate].append(doc.page_content)
            
            context_blocks = []
            for candidate, chunks in candidate_chunks.items():
                combined_text = "\n\n".join(chunks)
                block = f"Candidate: {candidate}\n{combined_text}"
                context_blocks.append(block)

            context = "\n\n----------------------\n\n".join(context_blocks)

            formatted_prompt = QA_CHAIN_PROMPT.format(
                context=context,
                question=question
            )

            response = llm.invoke(formatted_prompt)

            st.subheader("HR Evaluation Result")
            st.markdown(response.content)

            st.divider()
            st.subheader(f"Retrived Chunks in Analysis: {len(final_docs)}")

            for doc in final_docs:
                with st.expander(f"CV: {doc.metadata.get('candidate')}"):
                    st.text(doc.page_content)
                    
                    
                    
                    