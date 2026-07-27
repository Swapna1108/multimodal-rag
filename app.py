import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
import fitz
import hashlib
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(
    page_title="AskMyPDF",
    page_icon="🌸",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400;1,600&family=Inter:wght@300;400;500;600&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background: #0a0a0f !important;
}

.stApp {
    background: #0a0a0f !important;
}

[data-testid="stVerticalBlock"] > div {
    background: transparent !important;
    padding: 0 !important;
    border-radius: 0 !important;
    backdrop-filter: none !important;
}

p, div, span, label, li {
    color: #e2e8f0 !important;
}

[data-testid="stFileUploader"],
[data-testid="stFileUploader"] * {
    background: #13131a !important;
    color: #a78bfa !important;
    border-color: #2d2d3d !important;
}

[data-testid="stFileDropzone"] {
    background: #13131a !important;
    border: 2px dashed #2d2d3d !important;
    border-radius: 12px !important;
}

[data-testid="stFileDropzone"] * {
    color: #6b7280 !important;
}

[data-testid="stFileDropzone"] svg {
    fill: #6d28d9 !important;
}

input[type="text"], textarea {
    background: #13131a !important;
    border: 1.5px solid #2d2d3d !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    padding: 14px 18px !important;
    font-size: 0.95rem !important;
    font-family: 'Inter', sans-serif !important;
}

input[type="text"]:focus {
    border-color: #6d28d9 !important;
    box-shadow: 0 0 0 3px rgba(109,40,217,0.15) !important;
}

.stButton button {
    background: linear-gradient(135deg, #6d28d9, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    font-family: 'Inter', sans-serif !important;
    width: 100% !important;
    transition: 0.2s !important;
}

.stButton button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(109,40,217,0.35) !important;
}

.stSuccess {
    background: rgba(34,197,94,0.1) !important;
    border-left: 3px solid #22c55e !important;
    border-radius: 8px !important;
    color: #86efac !important;
}

.stSpinner > div { border-top-color: #6d28d9 !important; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2d2d3d; border-radius: 10px; }

#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── NAVBAR ──
st.markdown("""
<div style='
    background: #0d0d14;
    border-bottom: 1px solid #1e1e2e;
    padding: 1rem 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 2rem;
'>
    <div style='display:flex; align-items:center; gap:0.8rem;'>
        <span style='font-size:1.4rem;'>🌸</span>
        <span style='
            font-family: Cormorant Garamond, serif;
            font-size: 1.6rem;
            font-weight: 600;
            font-style: italic;
            color: #a78bfa;
            letter-spacing: 0.04em;
        '>AskMyPDF</span>
    </div>
    <div style='
        font-size: 0.8rem;
        color: #4b5563;
        font-family: Inter, sans-serif;
        letter-spacing: 0.05em;
    '>
        MULTIMODAL RAG · GROQ AI
    </div>
</div>
""", unsafe_allow_html=True)

# ── HERO ──
st.markdown("""
<div style='text-align:center; padding: 3rem 1rem 2.5rem;'>
    <div style='
        display: inline-block;
        background: rgba(109,40,217,0.12);
        border: 1px solid rgba(109,40,217,0.3);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.75rem;
        color: #a78bfa;
        letter-spacing: 0.1em;
        margin-bottom: 1.2rem;
        font-family: Inter, sans-serif;
        font-weight: 500;
    '>
        POWERED BY LLAMA 3.1 · GROQ · FAST
    </div>
    <div style='
        font-family: Cormorant Garamond, serif;
        font-size: 4rem;
        font-weight: 600;
        font-style: italic;
        color: #f1f5f9;
        line-height: 1.1;
        margin-bottom: 1rem;
        letter-spacing: 0.02em;
    '>
        Chat with any PDF.<br/>
        <span style='color: #a78bfa;'>Instantly.</span>
    </div>
    <div style='
        font-size: 1.05rem;
        color: #64748b;
        font-family: Inter, sans-serif;
        font-weight: 300;
        letter-spacing: 0.02em;
    '>
        Upload any PDF and ask natural language questions.<br/>
        Understands both text and images. Answers in seconds.
    </div>
</div>
""", unsafe_allow_html=True)

# ── FEATURE CARDS ──
st.markdown("""
<div style='
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin: 0 0 3rem;
'>
    <div style='background:#13131a; border:1px solid #1e1e2e; border-radius:16px; padding:1.2rem;'>
        <div style='font-size:1.5rem; margin-bottom:0.5rem;'>📄</div>
        <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; letter-spacing:0.08em; margin-bottom:0.3rem;'>STEP 1</div>
        <div style='font-size:0.95rem; color:#e2e8f0; font-weight:500; margin-bottom:0.3rem;'>Upload</div>
        <div style='font-size:0.8rem; color:#4b5563; line-height:1.5;'>Upload any PDF — notes, reports, research papers</div>
    </div>
    <div style='background:#13131a; border:1px solid #1e1e2e; border-radius:16px; padding:1.2rem;'>
        <div style='font-size:1.5rem; margin-bottom:0.5rem;'>🔍</div>
        <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; letter-spacing:0.08em; margin-bottom:0.3rem;'>STEP 2</div>
        <div style='font-size:0.95rem; color:#e2e8f0; font-weight:500; margin-bottom:0.3rem;'>Index</div>
        <div style='font-size:0.8rem; color:#4b5563; line-height:1.5;'>Text and images extracted and stored as embeddings</div>
    </div>
    <div style='background:#13131a; border:1px solid #1e1e2e; border-radius:16px; padding:1.2rem;'>
        <div style='font-size:1.5rem; margin-bottom:0.5rem;'>💬</div>
        <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; letter-spacing:0.08em; margin-bottom:0.3rem;'>STEP 3</div>
        <div style='font-size:0.95rem; color:#e2e8f0; font-weight:500; margin-bottom:0.3rem;'>Ask</div>
        <div style='font-size:0.8rem; color:#4b5563; line-height:1.5;'>Ask anything in natural language about your document</div>
    </div>
    <div style='background:#13131a; border:1px solid #1e1e2e; border-radius:16px; padding:1.2rem;'>
        <div style='font-size:1.5rem; margin-bottom:0.5rem;'>✨</div>
        <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; letter-spacing:0.08em; margin-bottom:0.3rem;'>STEP 4</div>
        <div style='font-size:0.95rem; color:#e2e8f0; font-weight:500; margin-bottom:0.3rem;'>Answer</div>
        <div style='font-size:0.8rem; color:#4b5563; line-height:1.5;'>Get grounded answers with source page citations</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='border-top:1px solid #1e1e2e; margin-bottom:2rem;'></div>", unsafe_allow_html=True)

# ── Load models ──
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_db():
    return chromadb.PersistentClient(path="data/chroma_db")

model = load_model()
client = load_db()

# ── Session state ──
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "collection" not in st.session_state:
    st.session_state.collection = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "images" not in st.session_state:
    st.session_state.images = []
if "last_question" not in st.session_state:
    st.session_state.last_question = ""

# ── Process PDF ──
def process_pdf(uploaded_file):
    pdf_path = f"data/{uploaded_file.name}"
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    doc = fitz.open(pdf_path)
    collection_name = uploaded_file.name.replace(".pdf","").replace(" ","_")[:50]
    try:
        client.delete_collection(name=collection_name)
    except:
        pass
    collection = client.get_or_create_collection(name=collection_name)
    pages_added = 0
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        if text.strip():
            embedding = model.encode(text).tolist()
            collection.add(
                ids=[f"page_{page_num+1}"],
                embeddings=[embedding],
                documents=[text],
                metadatas=[{"page_number": page_num+1}]
            )
            pages_added += 1
    os.makedirs("data/extracted_images", exist_ok=True)
    seen_hashes = set()
    images_saved = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            img_hash = hashlib.md5(image_bytes).hexdigest()
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)
            if len(image_bytes)/1024 < 10:
                continue
            image_ext = base_image["ext"]
            image_filename = f"data/extracted_images/page{page_num+1}_img{img_index+1}.{image_ext}"
            with open(image_filename, "wb") as f:
                f.write(image_bytes)
            images_saved.append(image_filename)
    return collection, pages_added, images_saved

# ── Retrieve ──
def retrieve_context(collection, query):
    query_embedding = model.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2,
        include=["documents","metadatas","distances"]
    )
    context = ""
    source_pages = []
    for i, doc in enumerate(results['documents'][0]):
        page_num = results['metadatas'][0][i]['page_number']
        context += f"[Page {page_num}]:\n{doc}\n\n"
        source_pages.append(page_num)
    avg_distance = sum(results['distances'][0]) / len(results['distances'][0])
    confidence = max(0, min(100, round((1 - avg_distance/2)*100)))
    return context, source_pages, confidence

# ── LAYOUT ──
left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown("""
    <div style='
        background: #13131a;
        border: 1px solid #1e1e2e;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    '>
        <div style='
            font-size: 0.75rem;
            color: #6d28d9;
            font-weight: 600;
            letter-spacing: 0.08em;
            margin-bottom: 0.8rem;
        '>UPLOAD DOCUMENT</div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type="pdf",
        label_visibility="collapsed"
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file and not st.session_state.pdf_processed:
        with st.spinner("Processing your PDF..."):
            col, pages, images = process_pdf(uploaded_file)
            st.session_state.collection = col
            st.session_state.images = images
            st.session_state.pdf_processed = True
            st.session_state.chat_history = []
            st.session_state.last_question = ""
        st.success(f"✅ {pages} pages indexed · {len(images)} diagrams found")

    if st.session_state.pdf_processed:
        st.markdown(f"""
        <div style='
            background: #13131a;
            border: 1px solid #1e1e2e;
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 1rem;
        '>
            <div style='
                font-size: 0.75rem;
                color: #6d28d9;
                font-weight: 600;
                letter-spacing: 0.08em;
                margin-bottom: 1rem;
            '>DOCUMENT STATUS</div>
            <div style='display:flex; gap:1rem;'>
                <div style='flex:1; background:#0a0a0f; border-radius:10px; padding:0.8rem; text-align:center;'>
                    <div style='font-size:1.4rem; color:#a78bfa; font-weight:600;'>{len(st.session_state.chat_history)}</div>
                    <div style='font-size:0.72rem; color:#4b5563; margin-top:2px;'>Questions</div>
                </div>
                <div style='flex:1; background:#0a0a0f; border-radius:10px; padding:0.8rem; text-align:center;'>
                    <div style='font-size:1.4rem; color:#a78bfa; font-weight:600;'>{len(st.session_state.images)}</div>
                    <div style='font-size:0.72rem; color:#4b5563; margin-top:2px;'>Diagrams</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.images:
            st.markdown("""
            <div style='
                background: #13131a;
                border: 1px solid #1e1e2e;
                border-radius: 16px;
                padding: 1.5rem;
                margin-bottom: 1rem;
            '>
                <div style='
                    font-size: 0.75rem;
                    color: #6d28d9;
                    font-weight: 600;
                    letter-spacing: 0.08em;
                    margin-bottom: 1rem;
                '>EXTRACTED DIAGRAMS</div>
            """, unsafe_allow_html=True)
            cols = st.columns(2)
            for i, img_path in enumerate(st.session_state.images):
                with cols[i % 2]:
                    st.image(img_path, use_column_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        if st.button("🔄 Upload New PDF"):
            st.session_state.pdf_processed = False
            st.session_state.chat_history = []
            st.session_state.last_question = ""
            st.rerun()

with right:
    st.markdown("""
    <div style='
        background: #13131a;
        border: 1px solid #1e1e2e;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        min-height: 480px;
    '>
        <div style='
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 1rem;
            border-bottom: 1px solid #1e1e2e;
            margin-bottom: 1.5rem;
        '>
            <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; letter-spacing:0.08em;'>CONVERSATION</div>
            <div style='
                background: rgba(109,40,217,0.15);
                border: 1px solid rgba(109,40,217,0.3);
                border-radius: 8px;
                padding: 3px 10px;
                font-size: 0.72rem;
                color: #a78bfa;
            '>GROQ · FAST</div>
        </div>
    """, unsafe_allow_html=True)

    if not st.session_state.chat_history:
        if st.session_state.pdf_processed:
            st.markdown("""
            <div style='text-align:center; padding:4rem 2rem; color:#2d2d3d;
                        font-family:Cormorant Garamond,serif; font-size:1.1rem; font-style:italic;'>
                ✨ Document ready — ask your first question below
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center; padding:4rem 2rem; color:#2d2d3d;
                        font-family:Cormorant Garamond,serif; font-size:1.1rem; font-style:italic;'>
                🌸 Upload a PDF on the left to begin
            </div>""", unsafe_allow_html=True)

    for chat in st.session_state.chat_history:
        st.markdown(f"""
        <div style='display:flex; justify-content:flex-end; margin:0 0 8px;'>
            <div style='
                background: #1e1e2e;
                color: #e2e8f0 !important;
                padding: 12px 16px;
                border-radius: 16px 16px 4px 16px;
                max-width: 78%;
                font-size: 0.9rem;
                line-height: 1.6;
                border: 1px solid #2d2d3d;
            '>{chat["question"]}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style='display:flex; justify-content:flex-start; margin:0 0 8px;'>
            <div style='
                background: rgba(109,40,217,0.1);
                color: #e2e8f0 !important;
                padding: 12px 16px;
                border-radius: 16px 16px 16px 4px;
                max-width: 78%;
                font-size: 0.9rem;
                line-height: 1.7;
                border-left: 3px solid #6d28d9;
                border-top: 1px solid rgba(109,40,217,0.2);
                border-right: 1px solid rgba(109,40,217,0.2);
                border-bottom: 1px solid rgba(109,40,217,0.2);
            '>{chat["answer"]}</div>
        </div>
        """, unsafe_allow_html=True)

        conf = chat["confidence"]
        bar_color = "#6d28d9" if conf >= 70 else "#4f46e5" if conf >= 40 else "#2d2d3d"
        sources_html = " ".join([
            f'<span style="background:#1e1e2e;color:#a78bfa !important;'
            f'border:1px solid #2d2d3d;border-radius:6px;'
            f'padding:2px 8px;font-size:0.75rem;">Page {p}</span>'
            for p in chat["sources"]
        ])
        st.markdown(f"""
        <div style='
            background: #0d0d14;
            border-radius: 10px;
            padding: 10px 14px;
            margin: 0 0 20px;
            border: 1px solid #1e1e2e;
            display: flex;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        '>
            <div style='font-size:0.78rem; color:#4b5563;'>
                Confidence <span style='color:#a78bfa; font-weight:600; margin-left:4px;'>{conf}%</span>
            </div>
            <div style='flex:1; min-width:80px; background:#1e1e2e; border-radius:4px; height:4px;'>
                <div style='background:{bar_color}; width:{conf}%; height:4px; border-radius:4px;'></div>
            </div>
            <div style='font-size:0.78rem; color:#4b5563;'>Sources: {sources_html}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.pdf_processed:
        st.markdown("""
        <div style='
            background: #13131a;
            border: 1px solid #1e1e2e;
            border-radius: 16px;
            padding: 1.2rem 1.5rem;
        '>
            <div style='
                font-size: 0.75rem;
                color: #6d28d9;
                font-weight: 600;
                letter-spacing: 0.08em;
                margin-bottom: 0.8rem;
            '>ASK A QUESTION</div>
        """, unsafe_allow_html=True)

        with st.form(key="question_form", clear_on_submit=True):
            question = st.text_input(
                "question",
                placeholder="e.g. What are the main topics covered?",
                label_visibility="collapsed"
            )
            submitted = st.form_submit_button("Send →")

        st.markdown("</div>", unsafe_allow_html=True)

        if submitted and question.strip() and question.strip() != st.session_state.last_question:
            st.session_state.last_question = question.strip()

            context, sources, confidence = retrieve_context(
                st.session_state.collection, question
            )
            prompt = f"""You are a helpful assistant. Answer ONLY from the context below.
If not found, say "I don't know based on the document."

Context:
{context}

Question: {question}
Answer:"""

            stream_box = st.empty()
            full_answer = ""

            stream = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                max_tokens=1000
            )

            for chunk in stream:
                token = chunk.choices[0].delta.content or ""
                full_answer += token
                stream_box.markdown(f"""
                <div style='
                    background: rgba(109,40,217,0.1);
                    color: #e2e8f0 !important;
                    padding: 12px 16px;
                    border-radius: 16px;
                    font-size: 0.9rem;
                    line-height: 1.7;
                    border: 1px solid rgba(109,40,217,0.2);
                    border-left: 3px solid #6d28d9;
                    margin-top: 1rem;
                '>{full_answer}▌</div>""", unsafe_allow_html=True)

            stream_box.empty()

            st.session_state.chat_history.append({
                "question": question,
                "answer": full_answer,
                "sources": sources,
                "confidence": confidence
            })
            st.rerun()
    else:
        st.markdown("""
        <div style='
            background: #13131a;
            border: 1px solid #1e1e2e;
            border-radius: 16px;
            padding: 1.2rem 1.5rem;
            text-align: center;
            color: #2d2d3d;
            font-style: italic;
            font-size: 0.9rem;
        '>
            👈 Upload a PDF first to start chatting
        </div>""", unsafe_allow_html=True)