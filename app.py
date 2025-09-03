# app.py
import os
import tempfile
from typing import List, Tuple

import streamlit as st

# --- Loaders / split ---
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Vector store / embeddings / LLM (imports non-dépréciés) ---
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM


# =========================
#   PARAMÈTRES (constants)
# =========================
APP_TITLE = "🌍 GeoCoach – Assistant GeoGuessr (KB → LLM fallback)"
LLM_MODEL = "llama3.1:8b"          # modèle LLM local via Ollama
EMBED_MODEL = "nomic-embed-text"    # modèle d'embedding via Ollama
VECTORSTORE_PATH = "vectordb_faiss_index"
KB_DIR = "kb"                       # dossier d’auto-ingestion
CHUNK_SIZE = 350
CHUNK_OVERLAP = 150
TOP_K = 8
THRESHOLD = 0.22  # seuil de similarité (0..1)

SYSTEM_RAG = (
    "Tu es GeoCoach, un assistant GeoGuessr. Réponds de manière concise, factuelle et justifiée "
    "EN TE BASANT UNIQUEMENT sur le CONTEXTE fourni. "
    "Si une information n'est pas dans le contexte, dis-le clairement."
)
SYSTEM_FALLBACK = (
    "Tu es GeoCoach. Donne des heuristiques GeoGuessr utiles (panneaux, circulation, langues, paysages, bollards, métas), "
    "sans inventer de faits spécifiques si tu n'es pas certain."
)


# =========================
#   CONFIG APP / HEADER
# =========================
st.set_page_config(page_title="GeoCoach – KB→LLM", page_icon="🌍", layout="wide")
st.title(APP_TITLE)
st.caption(
    "Le bot répond d’abord à partir de la base de connaissances (RAG). "
    "Si aucun passage n’est suffisamment pertinent (score < seuil), il interroge le modèle local (fallback)."
)


# =========================
#   RESSOURCES / ÉTAT
# =========================
@st.cache_resource(show_spinner=False)
def get_embeddings(model_name: str):
    return OllamaEmbeddings(model=model_name)

@st.cache_resource(show_spinner=False)
def get_llm(model_name: str):
    # Pour plus de déterminisme : OllamaLLM(model=model_name, temperature=0)
    return OllamaLLM(model=model_name)

embeddings = get_embeddings(EMBED_MODEL)
llm = get_llm(LLM_MODEL)

if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

# Chargement d’un index existant s’il est présent
if st.session_state.vectordb is None:
    faiss_idx = f"{VECTORSTORE_PATH}.faiss"
    faiss_pkl = f"{VECTORSTORE_PATH}.pkl"
    if os.path.exists(faiss_idx) and os.path.exists(faiss_pkl):
        try:
            st.session_state.vectordb = FAISS.load_local(
                VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True
            )
            st.success("✅ Index FAISS chargé depuis le disque.")
        except Exception as e:
            st.error(f"Échec du chargement de l'index existant : {e}")


# =========================
#   OUTILS D'INGESTION
# =========================
def load_docs_from_pathlike(filepath: str, original_name: str):
    """
    Charge un document selon son extension (pdf/docx/txt/md).
    """
    name = original_name.lower()
    if name.endswith(".pdf"):
        loader = PyPDFLoader(filepath)
    elif name.endswith(".docx"):
        loader = Docx2txtLoader(filepath)
    elif name.endswith(".txt") or name.endswith(".md"):
        loader = TextLoader(filepath, encoding="utf-8")
    else:
        raise ValueError("Format non pris en charge (pdf, docx, txt, md).")
    return loader.load()

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)

def ingest_uploaded_files(files: List):
    """
    Ingestion multi-fichiers via téléversement : découpe + index FAISS + persistance.
    """
    all_docs = []
    tmp_paths = []
    try:
        for up in files:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(up.read())
                tmp.flush()
                tmp_paths.append((tmp.name, up.name))

        for tmp_path, name in tmp_paths:
            all_docs.extend(load_docs_from_pathlike(tmp_path, name))

        split_docs = split_documents(all_docs)
        vectordb = FAISS.from_documents(split_docs, embeddings)
        vectordb.save_local(VECTORSTORE_PATH)
        st.session_state.vectordb = vectordb
        st.success(f"📚 {len(split_docs)} chunks indexés. Base sauvegardée.")
    finally:
        for tmp_path, _ in tmp_paths:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

def ingest_from_kb_folder_if_needed(kb_dir: str = KB_DIR):
    """
    Auto-ingestion depuis kb/ si aucun index présent ET dossier kb/ existant avec fichiers pris en charge.
    À appeler au démarrage, après tentative de chargement de l’index.
    """
    if st.session_state.vectordb is not None:
        return
    if os.path.exists(f"{VECTORSTORE_PATH}.faiss") and os.path.exists(f"{VECTORSTORE_PATH}.pkl"):
        return
    if not os.path.isdir(kb_dir):
        return

    support = (".txt", ".md", ".pdf", ".docx")
    files = [os.path.join(kb_dir, f) for f in os.listdir(kb_dir) if f.lower().endswith(support)]
    if not files:
        return

    all_docs = []
    for path in files:
        name = os.path.basename(path)
        all_docs.extend(load_docs_from_pathlike(path, name))

    split_docs = split_documents(all_docs)
    vectordb = FAISS.from_documents(split_docs, embeddings)
    vectordb.save_local(VECTORSTORE_PATH)
    st.session_state.vectordb = vectordb
    st.success(f"📚 KB auto-indexée depuis '{kb_dir}' ({len(split_docs)} chunks).")

# Auto-ingestion éventuelle
ingest_from_kb_folder_if_needed()


# =========================
#   RECHERCHE / RÉPONSES
# =========================
def similarity_search_with_scores(query: str, k: int):
    """
    Normalise le résultat des recherches en liste [(score: float, doc: Document), ...].
    Gère automatiquement les variantes d'API :
      - similarity_search_with_relevance_scores -> [(Document, score)]
      - similarity_search_with_score            -> [(Document, distance)]
      - similarity_search                       -> [Document] (score neutre 0.5)
    """
    vdb = st.session_state.vectordb
    if vdb is None:
        return []

    # 1) API "relevance scores" (0..1). Renvoie généralement (Document, score).
    if hasattr(vdb, "similarity_search_with_relevance_scores"):
        pairs = vdb.similarity_search_with_relevance_scores(query, k=k)
        normed = []
        for a, b in pairs:
            # si l'API renvoie (doc, score)
            if hasattr(a, "page_content"):  # a est Document
                doc, score = a, float(b)
            else:                           # sinon (score, doc) – cas improbable, mais on couvre
                score, doc = float(a), b
            normed.append((score, doc))
        # tri décroissant par score
        normed.sort(key=lambda x: x[0], reverse=True)
        return normed

    # 2) API "score" (distance). Renvoie généralement (Document, distance).
    if hasattr(vdb, "similarity_search_with_score"):
        pairs = vdb.similarity_search_with_score(query, k=k)
        normed = []
        for a, b in pairs:
            # si l'API renvoie (doc, distance)
            if hasattr(a, "page_content"):
                doc, dist = a, float(b)
            else:  # sinon (distance, doc)
                dist, doc = float(a), b
            # conversion distance -> pseudo-score [0..1]
            score = 1.0 / (1.0 + max(dist, 0.0))
            normed.append((score, doc))
        normed.sort(key=lambda x: x[0], reverse=True)
        return normed

    # 3) Fallback : pas de score dispo → score neutre
    docs = vdb.similarity_search(query, k=k)
    return [(0.5, d) for d in docs]


def rag_answer(query: str, hits: List[Tuple[float, object]]) -> str:
    """
    Construit et envoie un prompt RAG (strictement basé sur le contexte).
    """
    blocks = []
    for score, doc in hits:
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source", "unknown")
        blocks.append(f"[score={score:.2f}] ({os.path.basename(str(source))})\n{doc.page_content}")

    context = "\n\n---\n".join(blocks)
    prompt = (
        f"<<SYS>>{SYSTEM_RAG}<</SYS>>\n"
        f"CONTEXTE:\n{context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "INSTRUCTIONS:\n"
        "- Réponds UNIQUEMENT avec le CONTEXTE ci-dessus.\n"
        "- Si une information n'est pas présente, dis-le.\n"
        "- Sois concis et utile pour un joueur GeoGuessr.\n"
    )
    return llm.invoke(prompt)

def fallback_answer(query: str) -> str:
    """
    Réponse sans contexte (KB insuffisante) : heuristiques générales GeoGuessr.
    """
    prompt = (
        f"<<SYS>>{SYSTEM_FALLBACK}<</SYS>>\n"
        f"Question : {query}\n\n"
        "Donne des heuristiques générales (panneaux, circulation, langues, paysages, bollards, métas Google car)."
    )
    return llm.invoke(prompt)


# =========================
#   UI – INGESTION & Q/R
# =========================

st.subheader("💬 Pose ta question GeoGuessr")
question = st.text_area(
    "Exemples : « Panneaux triangulaires fond jaune + forêts de pins, quelle région ? »",
    height=110
)

def answer_question(q: str):
    if not q.strip():
        st.warning("Saisis une question.")
        return

    vdb = st.session_state.vectordb
    if vdb is None:
        st.info("Aucune base chargée : passage direct en mode fallback (LLM).")
        ans = fallback_answer(q)
        st.markdown("**Réponse (Fallback LLM) :**")
        st.success(ans)
        return

    hits = similarity_search_with_scores(q, k=TOP_K)
    if not hits:
        st.info("Aucun passage pertinent trouvé : fallback LLM.")
        ans = fallback_answer(q)
        st.markdown("**Réponse (Fallback LLM) :**")
        st.success(ans)
        return

    best_score = float(hits[0][0])
    st.write(f"Meilleur score de similarité : **{best_score:.2f}** (seuil = **{THRESHOLD:.2f}**)")

    if best_score >= THRESHOLD:
        ans = rag_answer(q, hits)
        st.markdown("**Réponse (RAG depuis la KB) :**")
        st.success(ans)

        with st.expander("📚 Passages utilisés (top-k)"):
            for score, doc in hits:
                meta = getattr(doc, "metadata", {}) or {}
                source = meta.get("source", "unknown")
                st.markdown(f"- **{score:.2f}** – _{os.path.basename(str(source))}_")
                st.write(doc.page_content)
    else:
        st.info("Similitude insuffisante : fallback LLM.")
        ans = fallback_answer(q)
        st.markdown("**Réponse (Fallback LLM) :**")
        st.success(ans)

if st.button("Envoyer", type="primary"):
    answer_question(question)
