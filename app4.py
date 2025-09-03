# app.py — GeoCoach (KB locale → RAG hybride extractif → LLM fallback)
import os
import re
from typing import List, Tuple, Optional

import streamlit as st

# ---------- Splitters / Loaders ----------
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

# ---------- Vector store / Embeddings / LLM ----------
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings  # Embeddings FR robustes
from langchain_community.llms import Ollama                       # LLM via Ollama

# ---------- BM25 (retrieval par mots-clés) ----------
from langchain_community.retrievers import BM25Retriever

# ---------- (Optionnel) Re-ranking par cross-encoder ----------
try:
    from sentence_transformers import CrossEncoder
    HAS_RERANKER = True
except Exception:
    HAS_RERANKER = False


# =========================
#   CONFIG APP / UI
# =========================
st.set_page_config(page_title="GeoCoach – KB locale", page_icon="🌍")
st.title("🌍 GeoCoach – Assistant GeoGuessr (KB locale → RAG hybride → LLM fallback)")
st.caption(
    "La base de connaissances provient **uniquement** du dossier `./kb/`. "
    "Le bot répond d’abord via RAG (vectoriel + BM25, extraction stricte). Si la KB est insuffisante, il bascule sur le LLM local."
)

# -------------------------
#   PARAMÈTRES (sidebar)
# -------------------------
LLM_MODEL = st.sidebar.text_input("Modèle LLM (Ollama)", value="llama3.1:8b")
VECTORSTORE_PATH = st.sidebar.text_input("Chemin index FAISS", value="vectordb_faiss_index")
KB_DIR = st.sidebar.text_input("Dossier KB", value="kb")

CHUNK_SIZE = st.sidebar.number_input("Taille de chunk", min_value=200, max_value=2000, value=500, step=25)
CHUNK_OVERLAP = st.sidebar.number_input("Chevauchement", min_value=0, max_value=400, value=130, step=10)

TOP_K = st.sidebar.number_input("Top-K", min_value=1, max_value=20, value=10, step=1)
THRESHOLD = st.sidebar.slider("Seuil RAG (0–1)", min_value=0.0, max_value=1.0, value=0.22, step=0.01)

# Hybridation retrieval
ALPHA = st.sidebar.slider("Pondération vectoriel (α)", 0.0, 1.0, 0.65, 0.05)

# Gating / fallback
HARD_MIN = st.sidebar.slider("Seuil dur de pertinence", 0.0, 1.0, 0.55, 0.01)
REQUIRE_OVERLAP = st.sidebar.checkbox("Exiger accord vectoriel + BM25", value=True)

# Options retrieval avancées
USE_MULTI = st.sidebar.checkbox("Reformulations (x3)", value=True)
USE_HYDE = st.sidebar.checkbox("HyDE (réponse hypothétique)", value=True)
USE_RERANK = st.sidebar.checkbox("Re-ranking (CrossEncoder)", value=HAS_RERANKER,
                                 help="Requiert sentence-transformers. Active automatiquement si installé.")

SYSTEM_RAG = (
    "Tu es GeoCoach, un assistant GeoGuessr. Tu dois être EXTRACTIF et FACTUEL. "
    "Interprète les quantificateurs de manière tolérante : « tous/toutes/100%/jamais/uniquement » "
    "peuvent signifier « la majorité/la plupart/presque tous/quasi jamais/généralement », sauf si le contexte dit explicitement le contraire. "
    "Réponds en français, PRINCIPALEMENT à partir du CONTEXTE fourni. "
    "1) Indices cités : cite mot-à-mot entre guillemets les fragments pertinents et indique la source. "
    "2) Inférence prudente : déduction finale uniquement si directement supportée par les citations. N’invente pas."
)

SYSTEM_FALLBACK = (
    "Tu es GeoCoach. Donne des heuristiques utiles (panneaux, circulation, langues, paysages, bollards, métas). "
    "Interprète les quantificateurs de manière tolérante (tous≈la majorité, jamais≈quasi jamais, etc.). "
    "Ne donne pas de faits spécifiques si tu n'es pas certain."
)


# =========================
#   ÉTAT / RESSOURCES
# =========================
if "vectordb" not in st.session_state:   st.session_state.vectordb = None
if "bm25" not in st.session_state:       st.session_state.bm25 = None
if "init_logs" not in st.session_state:  st.session_state.init_logs = []

@st.cache_resource(show_spinner=False)
def ensure_embeddings() -> HuggingFaceEmbeddings:
    # Embeddings multilingues FR robustes
    return HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")

@st.cache_resource(show_spinner=False)
def ensure_llm(model_name: str) -> Optional[Ollama]:
    try:
        return Ollama(model=model_name, temperature=0)
    except Exception as e:
        st.session_state.init_logs.append(f"LLM KO: {e}")
        return None

# =========================
#   CHARGEMENT / CHUNKING
# =========================
def strip_front_matter(text: str) -> str:
    m = re.match(r"^\s*---\s*\n.*?\n---\s*\n", text, flags=re.DOTALL)
    return text[m.end():] if m else text

def postprocess_chunks(chunks, min_len: int = 120):
    """Nettoie et ignore les mini-chunks (titres seuls, etc.)."""
    cleaned = []
    for doc in chunks:
        content = (doc.page_content or "").strip()
        content = re.sub(r"\n{3,}", "\n\n", content)
        if len(content) >= min_len:
            doc.page_content = content
            cleaned.append(doc)
    return cleaned

def load_docs_from_pathlike(filepath: str, original_name: str):
    """Charge un fichier et retourne une liste de Documents déjà chunqués."""
    name = original_name.lower()

    # PDF
    if name.endswith(".pdf"):
        docs = PyPDFLoader(filepath).load()
        for d in docs:
            m = d.metadata or {}
            m["source"] = original_name
            d.metadata = m
        rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        parts = rec.split_documents(docs)
        return postprocess_chunks(parts, min_len=120)

    # DOCX
    if name.endswith(".docx"):
        docs = Docx2txtLoader(filepath).load()
        for d in docs:
            m = d.metadata or {}
            m["source"] = original_name
            d.metadata = m
        rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        parts = rec.split_documents(docs)
        return postprocess_chunks(parts, min_len=120)

    # TXT / MD
    if name.endswith(".txt") or name.endswith(".md"):
        with open(filepath, "r", encoding="utf-8") as f:
            raw = strip_front_matter(f.read())

        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[
            ("#", "h1"), ("##", "h2"), ("###", "h3"),
        ])
        md_docs = md_splitter.split_text(raw)
        for d in md_docs:
            m = d.metadata or {}
            m["source"] = original_name
            d.metadata = m

        rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        out = []
        for d in md_docs:
            out.extend(rec.split_documents([d]))
        return postprocess_chunks(out, min_len=120)

    raise ValueError("Format non pris en charge (pdf, docx, txt, md).")

def build_index_from_kb(kb_dir: str, embeddings: HuggingFaceEmbeddings) -> Optional[FAISS]:
    """Construit FAISS + BM25 à partir de ./kb/ et persiste FAISS."""
    if not os.path.isdir(kb_dir):
        st.error(f"Le dossier KB '{kb_dir}' est introuvable.")
        return None

    support = (".txt", ".md", ".pdf", ".docx")
    files = [os.path.join(kb_dir, f) for f in os.listdir(kb_dir) if f.lower().endswith(support)]
    if not files:
        st.error(f"Aucun fichier supporté trouvé dans '{kb_dir}'.")
        return None

    all_docs = []
    for path in sorted(files):
        try:
            docs = load_docs_from_pathlike(path, os.path.basename(path))
            all_docs.extend(docs)
        except Exception as e:
            st.warning(f"[IGNORÉ] {os.path.basename(path)} : {e}")

    if not all_docs:
        st.error("Après nettoyage, aucun document exploitable.")
        return None

    # FAISS
    vectordb = FAISS.from_documents(all_docs, embeddings)
    vectordb.save_local(VECTORSTORE_PATH)

    # BM25 (conservé en mémoire)
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = int(TOP_K)

    st.session_state.bm25 = bm25
    st.session_state.all_docs = all_docs
    return vectordb

def load_or_build_index():
    emb = ensure_embeddings()

    faiss_idx = f"{VECTORSTORE_PATH}.faiss"
    faiss_pkl = f"{VECTORSTORE_PATH}.pkl"
    if os.path.exists(faiss_idx) and os.path.exists(faiss_pkl):
        try:
            vdb = FAISS.load_local(VECTORSTORE_PATH, emb, allow_dangerous_deserialization=True)
            st.success("✅ Index FAISS chargé depuis le disque.")
            # (re)crée BM25 depuis le dossier (léger, sûr)
            build_index_from_kb(KB_DIR, emb)
            return vdb
        except Exception as e:
            st.warning(f"Chargement de l'index existant impossible : {e}. Reconstruction…")

    st.info("Construction de l'index FAISS depuis la KB locale…")
    vdb = build_index_from_kb(KB_DIR, emb)
    if vdb:
        st.success("📚 Index reconstruit avec succès.")
    return vdb

# Charge/Construit au démarrage
st.session_state.vectordb = load_or_build_index()

# =========================
#   RETRIEVAL / RANKING
# =========================
def similarity_search_with_scores(query: str, k: int) -> List[Tuple[float, object]]:
    """Vectoriel : normalise en [(score, doc)]."""
    vdb = st.session_state.vectordb
    if vdb is None:
        return []

    if hasattr(vdb, "similarity_search_with_relevance_scores"):
        pairs = vdb.similarity_search_with_relevance_scores(query, k=k)
        normed = []
        for a, b in pairs:
            if hasattr(a, "page_content"):  # (doc, score)
                doc, score = a, float(b)
            else:
                score, doc = float(a), b
            normed.append((score, doc))
        normed.sort(key=lambda x: x[0], reverse=True)
        return normed

    if hasattr(vdb, "similarity_search_with_score"):
        pairs = vdb.similarity_search_with_score(query, k=k)  # (doc, distance)
        normed = []
        for a, b in pairs:
            if hasattr(a, "page_content"):
                doc, dist = a, float(b)
            else:
                dist, doc = float(a), b
            score = 1.0 / (1.0 + max(dist, 0.0))
            normed.append((score, doc))
        normed.sort(key=lambda x: x[0], reverse=True)
        return normed

    docs = vdb.similarity_search(query, k=k)
    return [(0.5, d) for d in docs]

def bm25_search(query: str, k: int) -> List[Tuple[float, object]]:
    """BM25 : renvoie [(score heuristique 0..1, doc)]."""
    bm25 = st.session_state.get("bm25")
    if not bm25:
        return []
    docs = bm25.get_relevant_documents(query)[:k]
    res = []
    for d in docs:
        text = (d.page_content or "").lower()
        tok = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
        hits = sum(text.count(t) for t in tok)
        score = min(1.0, 0.15 + 0.07 * hits)  # simple borne 0..1
        res.append((score, d))
    res.sort(key=lambda x: x[0], reverse=True)
    return res

def expand_queries_with_llm(query: str, n: int = 3) -> List[str]:
    llm = ensure_llm(LLM_MODEL)
    if llm is None:
        return []
    prompt = (
        "<<SYS>>Tu reformules des questions GeoGuessr en français, en gardant le sens et en variant les mots-clés. "
        "Réponds par une liste, une reformulation par ligne, sans numérotation.<</SYS>>\n"
        f"Question: {query}\nReformule {n} variantes concises :"
    )
    out = llm.invoke(prompt)
    variants = [line.strip("-• \t") for line in out.splitlines() if line.strip()]
    return variants[:n]

def hyde_generate(query: str) -> str:
    llm = ensure_llm(LLM_MODEL)
    if llm is None:
        return ""
    prompt = (
        "<<SYS>>Rédige un bref paragraphe hypothétique (100-180 mots) "
        "qui répondrait à la question GeoGuessr, en citant des indices typiques "
        "(panneaux, marquage, circulation, langue, paysage). "
        "Pas de liste, pas de pays tranché si incertain.<</SYS>>\n"
        f"Question: {query}\nParagraphe:"
    )
    return llm.invoke(prompt).strip()

def retrieve_candidates(query: str, k_each: int = 10, k_final: int = 10, alpha: float = 0.65) -> List[Tuple[float, object]]:
    """Hybridation vectoriel (α) + BM25 (1-α) + (optionnel) multi-reformulations + HyDE + boost mots-clés."""
    pool = {}

    # 1) vectoriel + bm25 sur la requête
    vec_hits = similarity_search_with_scores(query, k=k_each)
    kw_hits  = bm25_search(query, k=k_each)

    # 2) reformulations
    if USE_MULTI:
        for q2 in expand_queries_with_llm(query, n=3):
            vec_hits += similarity_search_with_scores(q2, k=k_each)
            kw_hits  += bm25_search(q2, k=k_each)

    # 3) HyDE
    if USE_HYDE:
        hypo = hyde_generate(query)
        if hypo:
            vec_hits += similarity_search_with_scores(hypo, k=k_each)
            kw_hits  += bm25_search(hypo, k=k_each)

    # 4) fusion & pondération de base
    def add_to_pool(score: float, doc):
        key = (doc.metadata.get("source", ""), (doc.page_content or "")[:120])
        if key in pool:
            pool[key] = (max(pool[key][0], score), doc)
        else:
            pool[key] = (score, doc)

    for s, d in vec_hits:
        add_to_pool(s * alpha, d)
    for s, d in kw_hits:
        add_to_pool(s * (1.0 - alpha), d)

    merged = list(pool.values())

    # 5) boost par mots-clés exacts de la requête
    keywords = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 3]
    boosted = []
    for s, d in merged:
        text = (d.page_content or "").lower()
        hits = sum(text.count(k) for k in keywords)
        s2 = min(1.0, s + 0.05 * hits)  # boost léger
        boosted.append((s2, d))

    boosted.sort(key=lambda x: x[0], reverse=True)
    return boosted[:k_final]

# Collecteur et mesure de chevauchement
def collect_hits(query: str, k_each: int, k_final: int, alpha: float):
    """Retourne (vec_hits, kw_hits, merged_hits, overlap_count)."""
    vec_hits = similarity_search_with_scores(query, k=k_each)
    kw_hits  = bm25_search(query, k=k_each)

    merged_hits = retrieve_candidates(query, k_each=k_each, k_final=k_final, alpha=alpha)

    def key_of(doc):
        return (doc.metadata.get("source", ""), (doc.page_content or "")[:120])

    vec_keys = {key_of(d) for _, d in vec_hits}
    kw_keys  = {key_of(d) for _, d in kw_hits}
    overlap_count = len(vec_keys & kw_keys)
    return vec_hits, kw_hits, merged_hits, overlap_count

# (Optionnel) Re-ranking CrossEncoder
@st.cache_resource(show_spinner=False)
def get_reranker():
    if not HAS_RERANKER:
        return None
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_hits(query: str, hits: List[Tuple[float, object]], top_n: int = 10):
    re_model = get_reranker()
    if not re_model or not hits:
        return hits[:top_n]
    pairs = [(query, d.page_content) for _, d in hits]
    scores = re_model.predict(pairs)  # plus haut = mieux
    mixed = []
    for (old_s, d), s2 in zip(hits, scores):
        new_s = 0.7*float(s2) + 0.3*float(old_s)  # mélange léger
        mixed.append((new_s, d))
    mixed.sort(key=lambda x: x[0], reverse=True)
    return mixed[:top_n]

# =========================
#   ROUTEUR DE RÈGLES
# =========================

# =========================
#   GÉNÉRATION DE RÉPONSE
# =========================
def rag_answer(query: str, hits: List[Tuple[float, object]]) -> str:
    llm = ensure_llm(LLM_MODEL)
    if llm is None:
        return "Erreur : LLM indisponible (Ollama)."

    filtered = [(s, d) for (s, d) in hits if (getattr(d, "page_content", "") and len(d.page_content.strip()) >= 80)]
    if not filtered:
        return "Le contexte récupéré est trop pauvre (titres/vides). Enrichis la KB ou reconstruit l’index."

    blocks = []
    for score, doc in filtered:
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source", "unknown")
        blocks.append(f"[score={score:.2f}] ({os.path.basename(str(source))})\n{doc.page_content.strip()}")

    context = "\n\n---\n".join(blocks)
    prompt = (
        f"<<SYS>>{SYSTEM_RAG}<</SYS>>\n"
        f"CONTEXTE:\n{context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "FORMAT DE RÉPONSE OBLIGATOIRE :\n"
        "1) Indices cités (verbatim) :\n"
        "- « …citation exacte… » (source)\n"
        "- « …citation exacte… » (source)\n"
        "2) Inférence prudente :\n"
        "- Déduction finale (si et seulement si directement supportée par les citations)."
    )
    return llm.invoke(prompt)

def fallback_answer(query: str) -> str:
    llm = ensure_llm(LLM_MODEL)
    if llm is None:
        return "Erreur : LLM indisponible (Ollama)."
    prompt = (
        f"<<SYS>>{SYSTEM_FALLBACK}<</SYS>>\n"
        f"Question : {query}\n\n"
        "Donne des heuristiques générales (panneaux, circulation, langues, paysages, bollards, métas Google car)."
    )
    return llm.invoke(prompt)

# =========================
#   DIAGNOSTIC KB / INDEX
# =========================
with st.expander("🔎 Diagnostic KB"):
    if os.path.isdir(KB_DIR):
        files = [f for f in os.listdir(KB_DIR) if f.lower().endswith((".md", ".txt", ".pdf", ".docx"))]
        if not files:
            st.info("Aucun fichier supporté trouvé dans `kb/`.")
        else:
            for f in sorted(files):
                path = os.path.join(KB_DIR, f)
                size = os.path.getsize(path)
                st.write(f"- {f} — {size} octets")
            st.caption("Astuce : un .md de < 300–500 octets est souvent trop court (titre seul).")
    else:
        st.info(f"Le dossier `{KB_DIR}` n'existe pas encore.")

if st.button("🔁 Reconstruire l’index depuis `kb/`"):
    emb = ensure_embeddings()
    vdb = build_index_from_kb(KB_DIR, emb)
    st.session_state.vectordb = vdb
    if vdb:
        st.success("Index reconstruit.")

st.divider()

# =========================
#   Q/R
# =========================
st.subheader("💬 Pose ta question GeoGuessr")
question = st.text_area(
    "Exemples : « Panneaux triangulaires fond jaune + forêts de pins, quelle région ? »",
    height=110
)

def answer_question(q: str):
    q = (q or "").strip()
    if not q:
        st.warning("Saisis une question.")
        return

    # 1) Vérifier l’index
    if st.session_state.vectordb is None:
        st.info("Aucun index n'est chargé (KB). Reconstruis l’index d’abord.")
        return

    # 2) Récupération hybride + métriques
    k_each = max(int(TOP_K), 10)
    vec_hits, kw_hits, hits, overlap = collect_hits(
        q, k_each=k_each, k_final=int(TOP_K), alpha=float(ALPHA)
    )

    if not hits:
        st.info("Aucun passage pertinent trouvé : fallback LLM.")
        ans = fallback_answer(q)
        st.markdown("**Réponse (Fallback LLM) :**")
        st.success(ans)
        return

    # (Optionnel) re-ranking précis
    if USE_RERANK:
        hits = rerank_hits(q, hits, top_n=int(TOP_K))

    best_score = float(hits[0][0])
    st.write(
        f"Meilleur score de similarité : **{best_score:.2f}** (seuil RAG = **{THRESHOLD:.2f}**).  "
        f"Chevauchement vec+BM25 : **{overlap}**"
    )

    # 3) Gate de pertinence → RAG vs fallback
    passes_gate = True
    if REQUIRE_OVERLAP and overlap == 0:
        passes_gate = False
    if best_score < HARD_MIN:
        passes_gate = False

    if passes_gate and best_score >= THRESHOLD:
        ans = rag_answer(q, hits)
        st.markdown("**Réponse (RAG depuis la KB – extraction stricte) :**")
        st.success(ans)

        with st.expander("📚 Passages utilisés (top-k)"):
            for score, doc in hits:
                meta = getattr(doc, "metadata", {}) or {}
                source = meta.get("source", "unknown")
                st.markdown(f"- **{score:.2f}** – _{os.path.basename(str(source))}_")
                st.write(doc.page_content)
    else:
        st.info("Contexte jugé insuffisant (gate non franchi) → fallback LLM.")
        ans = fallback_answer(q)
        st.markdown("**Réponse (Fallback LLM) :**")
        st.success(ans)

if st.button("Envoyer", type="primary"):
    answer_question(question)

st.divider()

# =========================
#   Logs init (si besoin)
# =========================
if st.session_state.init_logs:
    with st.expander("⚠️ Logs d’initialisation"):
        for e in st.session_state.init_logs:
            st.error(e)
