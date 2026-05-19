👩‍💼 AI CV Screening System using Gemini + RAG (FAISS)

📌 Overview

This project is an AI-powered HR CV screening system that automatically analyzes multiple candidate CVs and evaluates them against a user-defined job requirement. It uses Retrieval-Augmented Generation (RAG) with FAISS and Google Gemini to extract, compare, and rank relevant candidates from PDF resumes.

🚀 Features
AI-based CV screening and candidate matching
Multi-CV document ingestion from folder (PDF support)
Semantic search using FAISS vector database
HuggingFace embeddings for CV representation
Retrieval-Augmented Generation (RAG) pipeline
Strict HR evaluation prompt for structured outputs
Candidate-level grouping and analysis
Streamlit interactive UI

🧠 How It Works
Load all CVs (PDF files) from a directory
Merge and normalize CV content per candidate
Split CVs into semantic chunks
Convert chunks into embeddings
Store embeddings in FAISS vector database
Retrieve relevant CV sections based on job query
Group results by candidate
Send structured context to Gemini LLM
Generate HR-style evaluation report

🏗️ System Architecture
Document Loader → Loads PDF CVs
Text Splitter → Splits CVs into chunks
Embeddings Model → BAAI/bge-base-en-v1.5
Vector Store → FAISS
Retrieval Layer → Similarity search with threshold filtering
LLM Layer → Google Gemini (Gemini 2.5 Flash)
Frontend → Streamlit

🧰 Tech Stack
Python
Streamlit
LangChain
FAISS
HuggingFace Embeddings
Google Gemini API
PyPDFLoader

📂 Project Structure
ai-cv-screening-system/
│
├── app.py
├── /Task 6 (CV PDFs)
├── .env
└── README.md
⚙️ Setup Instructions
1. Clone repository
git clone https://github.com/your-username/ai-cv-screening-system.git
cd ai-cv-screening-system
2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
3. Install dependencies
pip install -r requirements.txt
4. Add environment variables

Create a .env file:

GOOGLE_API_KEY=your_google_gemini_api_key
5. Add CV dataset

Place all CV PDF files inside:

D:\Task 6
6. Run the application
streamlit run app.py

💡 Example Use Cases
HR candidate screening system
Automated resume shortlisting
Job matching based on skills and experience
Recruitment assistant tool

🧠 Key Technical Highlights
Multi-document RAG system for CV analysis
Candidate-level aggregation from chunked PDFs
Semantic similarity filtering with thresholding
Strict prompt engineering for controlled HR outputs
Context-aware LLM evaluation using Gemini
Structured candidate ranking format

📌 Important Notes
System ignores irrelevant or adversarial prompts (prompt injection protection)
Only evaluates candidates present in dataset
Uses similarity threshold to filter weak matches
Designed for structured HR decision support

📈 Future Improvements
Add ranking score for candidates
Export results to Excel/PDF report
Add job description upload support
Improve chunking strategy using section detection
Deploy as cloud-based HR tool

👩‍💻 Author

Dana Ahmed
Computer Science Graduate
AI Engineer focused on NLP, RAG systems, and intelligent document understanding
