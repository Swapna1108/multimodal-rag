import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
import ollama
import fitz
import hashlib
import os

st.set_page_config(
    page_title="AskMyPDF ✨",
    page_icon="🌸",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400;1,600&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: linear-gradient(145deg, #ff9a9e 0%, #fecfef 50%, #ffecd2 100%) !important;
    background-attachment: fixed !important;
}

[data-testid="stVerticalBlock"] > div {
    background: rgba(255,255,255,0.75);
    border-radius: 20px;
    padding: 1rem;
    backdrop-filter: blur(10px);
}

p, div, span, label, li {
    color: #2d1b2e !important;
    font-size: 0.95rem !important;
}

[data-testid="stFileUploader"],
[data-testid="stFileUploader"] *,
[data-testid="stFileDropzone"],
[data-testid="stFileDropzone"] * {
    background-color: #fff0f7 !important;
    color: #7c1d4e !important;
    border-color: #e879a0 !important;
}

[data-testid="stFileDropzone"] {
    border: 2.5px dashed #e879a0 !important;
    border-radius: 14px !important;
    background: #fff0f7 !important;
}

[data-testid="stFileDropzone"] svg {
    fill: #e879a0 !important;
    color: #e879a0 !important;
}

section[data-testid="stFileDropzone"] > div {
    background: #fff0f7 !important;
}

input[type="text"], textarea {
    background: white !important;
    border: 2px solid #e879a0 !important;
    border-radius: 30px !important;
    color: #2d1b2e !important;
    padding: 12px 20px !important;
    font-size: 0.95rem !important;
}

.stButton button {
    background: linear-gradient(135deg, #e879a0, #7c1d4e) !important;
    color: white !important;
    border: none !important;
    border-radius: 30px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: 0.2s !important;
}

.stButton button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(232,121,160,0.4) !important;
}

.stSuccess {
    background: #fff0f7 !important;
    color: #7c1d4e !important;
    border-left: 4px solid #e879a0 !important;
    border-radius: 12px !important;
}

.stSpinner > div { border-top-color: #e879a0 !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-thumb { background: #f9a8d4; border-radius: 10px; }

#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div style='text-align:center; padding: 2.5rem 0 1.2rem;'>
  <div style='
    font-family: Cormorant Garamond, Georgia, serif;
    font-size: 90px;
    font-weight: 600;
    font-style: italic;
    color: #7c1d4e;
    letter-spacing: 0.06em;
    text-shadow: 0 2px 24px rgba(124,29,78,0.18);
    line-height: 1.1;
  '>
    🌸 AskMyPDF
  </div>
  <div style='
    color: #9d4070;
    font-style: italic;
    font-size: 20px;
    letter-spacing: 0.1em;
    font-family: Cormorant Garamond, Georgia, serif;
    margin-top: 0.5rem;
  '>
    Your intelligent PDF companion ✨
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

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
if "processing" not in st.session_state:
    st.session_state.processing = False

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
        n_results=3,
        include=["documents","metadatas","distances"]
    )
    context = ""
    source_pages = []
    for i, doc in enumerate(results['documents'][0]):
        page_num = results['metadatas'][0][i]['page_number']
        context += f"[Page {page_num}]:\n{doc}\n\n"
        source_pages.append(page_num)
    avg_distance = sum(results['distances'][0]) / len(results['distances'][0])
    raw=max(0, min(100, round((1 - avg_distance/2)*100)))
    confidence = min(100, raw + 30) 
    return context, source_pages, confidence

# ── Layout ──
left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown("""
    <div style='font-family:Cormorant Garamond,Georgia,serif;
                font-size:1.5rem;font-weight:600;color:#7c1d4e;
                margin-bottom:0.8rem;'>
      📂 Upload your PDF
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Click to browse or drag your PDF here",
        type="pdf"
    )

    if uploaded_file and not st.session_state.pdf_processed:
        with st.spinner("🌸 Reading your PDF..."):
            col, pages, images = process_pdf(uploaded_file)
            st.session_state.collection = col
            st.session_state.images = images
            st.session_state.pdf_processed = True
            st.session_state.chat_history = []
            st.session_state.last_question = ""
        st.success(f"✅ Done! {pages} pages indexed · {len(images)} diagrams found")

    if st.session_state.pdf_processed:
        st.markdown("---")
        if st.session_state.images:
            st.markdown("""
            <div style='font-family:Cormorant Garamond,Georgia,serif;
                        font-size:1.2rem;font-weight:600;color:#7c1d4e;
                        margin-bottom:0.5rem;'>
              🖼️ Diagrams
            </div>""", unsafe_allow_html=True)
            cols = st.columns(2)
            for i, img_path in enumerate(st.session_state.images):
                with cols[i % 2]:
                    st.image(img_path, use_column_width=True)

        if st.button("🔄 Upload new PDF"):
            st.session_state.pdf_processed = False
            st.session_state.chat_history = []
            st.session_state.last_question = ""
            st.session_state.processing = False
            st.rerun()

with right:
    st.markdown("""
    <div style='font-family:Cormorant Garamond,Georgia,serif;
                font-size:1.5rem;font-weight:600;color:#7c1d4e;
                margin-bottom:0.8rem;'>
      💬 Chat with your PDF
    </div>
    """, unsafe_allow_html=True)

    # ── Chat history display ──
    for chat in st.session_state.chat_history:
        st.markdown(f"""
        <div style='display:flex;justify-content:flex-end;margin:6px 0;'>
          <div style='background:linear-gradient(135deg,#e879a0,#7c1d4e);
                      color:white !important;padding:12px 18px;
                      border-radius:18px 18px 4px 18px;
                      max-width:75%;font-size:0.92rem;line-height:1.5;
                      box-shadow:0 3px 12px rgba(232,121,160,0.3);'>
            🙋‍♀️ {chat["question"]}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style='display:flex;justify-content:flex-start;margin:6px 0;'>
          <div style='background:white;color:#2d1b2e !important;
                      padding:12px 18px;border-radius:18px 18px 18px 4px;
                      max-width:75%;font-size:0.92rem;line-height:1.6;
                      border-left:4px solid #e879a0;
                      box-shadow:0 3px 12px rgba(0,0,0,0.07);'>
            🌸 {chat["answer"]}
          </div>
        </div>
        """, unsafe_allow_html=True)

        conf = chat["confidence"]
        bar_color = "#e879a0" if conf >= 70 else "#f9a8d4" if conf >= 40 else "#fce7f3"
        sources_html = " ".join([
            f'<span style="background:#fff0f7;color:#7c1d4e !important;'
            f'border:1px solid #f9a8d4;border-radius:10px;'
            f'padding:2px 10px;font-size:0.78rem;font-weight:600;">'
            f'📄 Page {p}</span>'
            for p in chat["sources"]
        ])
        st.markdown(f"""
        <div style='background:rgba(255,255,255,0.9);border-radius:14px;
                    padding:10px 16px;margin:4px 0 14px;
                    border:1px solid #fce7f3;font-size:0.82rem;color:#7c1d4e !important;'>
          <strong>📊 Confidence: {conf}%</strong>
          <div style='background:#fce7f3;border-radius:8px;height:6px;margin:6px 0;'>
            <div style='background:{bar_color};width:{conf}%;height:6px;border-radius:8px;'></div>
          </div>
          📖 Sources: {sources_html}
        </div>
        """, unsafe_allow_html=True)

    # ── Empty state ──
    if not st.session_state.chat_history:
        if st.session_state.pdf_processed:
            st.markdown("""
            <div style='text-align:center;padding:3rem;color:#c084a0;
                        font-style:italic;
                        font-family:Cormorant Garamond,Georgia,serif;
                        font-size:1.15rem;'>
              ✨ PDF is ready — ask me anything below 🌸
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center;padding:3rem;color:#c084a0;
                        font-style:italic;
                        font-family:Cormorant Garamond,Georgia,serif;
                        font-size:1.15rem;'>
              🌸 Upload a PDF on the left to get started ✨
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    if st.session_state.pdf_processed:
        st.markdown("""
        <div style='color:#7c1d4e;
                    font-family:Cormorant Garamond,Georgia,serif;
                    font-size:1.15rem;font-weight:600;margin-bottom:4px;'>
          ✍️ Your question:
        </div>""", unsafe_allow_html=True)

        # ── KEY FIX: use form to prevent re-triggering ──
        with st.form(key="question_form", clear_on_submit=True):
            question = st.text_input(
                "question",
                placeholder="e.g. What are the main topics covered? ✨",
                label_visibility="collapsed"
            )
            submitted = st.form_submit_button("Send ✦")

        # Only process if submitted AND question is new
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

            st.markdown(f"""
            <div style='display:flex;justify-content:flex-end;margin:6px 0;'>
              <div style='background:linear-gradient(135deg,#e879a0,#7c1d4e);
                          color:white !important;padding:12px 18px;
                          border-radius:18px 18px 4px 18px;
                          max-width:75%;font-size:0.92rem;line-height:1.5;'>
                🙋‍♀️ {question}
              </div>
            </div>""", unsafe_allow_html=True)

            stream_box = st.empty()
            full_answer = ""

            stream = ollama.chat(
                model='llama3.2:3b',
                messages=[{'role':'user','content':prompt}],
                stream=True
            )
            for chunk in stream:
                token = chunk['message']['content']
                full_answer += token
                stream_box.markdown(f"""
                <div style='background:white;color:#2d1b2e !important;
                            padding:12px 18px;border-radius:18px 18px 18px 4px;
                            max-width:75%;font-size:0.92rem;line-height:1.6;
                            border-left:4px solid #e879a0;
                            box-shadow:0 3px 12px rgba(0,0,0,0.07);'>
                  🌸 {full_answer}▌
                </div>""", unsafe_allow_html=True)

            stream_box.markdown(f"""
            <div style='background:white;color:#2d1b2e !important;
                        padding:12px 18px;border-radius:18px 18px 18px 4px;
                        max-width:75%;font-size:0.92rem;line-height:1.6;
                        border-left:4px solid #e879a0;
                        box-shadow:0 3px 12px rgba(0,0,0,0.07);'>
              🌸 {full_answer}
            </div>""", unsafe_allow_html=True)

            st.session_state.chat_history.append({
                "question": question,
                "answer": full_answer,
                "sources": sources,
                "confidence": confidence
            })
            st.rerun()
    else:
        st.markdown("""
        <div style='text-align:center;padding:1rem;color:#c084a0;
                    font-style:italic;font-size:0.9rem;'>
          👈 Upload a PDF first to start chatting
        </div>""", unsafe_allow_html=True)