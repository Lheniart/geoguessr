# app.py — GeoCoach : KB locale → RAG → fallback + Vision 2-passes (description -> classification)

import os, re, io, json, base64, traceback
from typing import List, Tuple, Optional, Dict, Any

import streamlit as st
from PIL import Image

# ===== LangChain (texte) =====
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_community.retrievers import BM25Retriever

# (optionnel) re-ranking
try:
    from sentence_transformers import CrossEncoder
    HAS_RERANKER = True
except Exception:
    HAS_RERANKER = False


# =========================
#   UI / CONFIG
# =========================
st.set_page_config(page_title="GeoCoach – KB locale", page_icon="🌍")
st.title("🌍 GeoCoach – Assistant GeoGuessr (KB locale → RAG → fallback + Vision)")

LLM_MODEL    = st.sidebar.text_input("Modèle LLM (texte)", "llama3.1:8b")
VISION_MODEL = st.sidebar.text_input("Modèle Vision (image)", "llava:7b")
KB_DIR       = st.sidebar.text_input("Dossier KB", "kb")
INDEX_PATH   = st.sidebar.text_input("Chemin index FAISS", "vectordb_faiss_index")

CHUNK_SIZE    = st.sidebar.number_input("Taille de chunk", 200, 2000, 600, 50)
CHUNK_OVERLAP = st.sidebar.number_input("Chevauchement", 0, 400, 120, 10)

TOP_K      = st.sidebar.number_input("Top-K", 1, 20, 10, 1)
THRESHOLD  = st.sidebar.slider("Seuil RAG", 0.0, 1.0, 0.22, 0.01)
HARD_MIN   = st.sidebar.slider("Seuil dur", 0.0, 1.0, 0.55, 0.01)
ALPHA      = st.sidebar.slider("Pondération vectoriel α", 0.0, 1.0, 0.65, 0.05)
REQUIRE_OVERLAP = st.sidebar.checkbox("Exiger accord vec+BM25", True)
USE_RERANK = st.sidebar.checkbox("Re-ranking (CrossEncoder)", HAS_RERANKER)

st.session_state["VISION_MODEL"] = VISION_MODEL


# =========================
#   Embeddings / LLM
# =========================
@st.cache_resource(show_spinner=False)
def ensure_embeddings():
    return HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")

@st.cache_resource(show_spinner=False)
def ensure_llm(model: str):
    try:
        return Ollama(model=model, temperature=0)
    except Exception as e:
        st.error(f"LLM indisponible ({model}) : {e}")
        return None


# =========================
#   KB: chargement / index
# =========================
def strip_front_matter(text: str) -> str:
    m = re.match(r"^\s*---\s*\n.*?\n---\s*\n", text, flags=re.DOTALL)
    return text[m.end():] if m else text

def split_doc_text(raw: str):
    md = MarkdownHeaderTextSplitter(headers_to_split_on=[("#","h1"),("##","h2"),("###","h3")]).split_text(raw)
    rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    out = []
    for d in md: out.extend(rec.split_documents([d]))
    cleaned = []
    for d in out:
        content = (d.page_content or "").strip()
        if len(content) >= 120:
            m = d.metadata or {}; m.setdefault("source", "unknown"); d.metadata = m
            cleaned.append(d)
    return cleaned

def load_docs_from_file(path: str):
    name = os.path.basename(path).lower()
    if name.endswith(".md") or name.endswith(".txt"):
        raw = open(path, "r", encoding="utf-8").read()
        return split_doc_text(strip_front_matter(raw))
    if name.endswith(".pdf"):
        docs = PyPDFLoader(path).load()
        for d in docs: d.metadata = {"source": os.path.basename(path)}
        rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        return [dd for dd in rec.split_documents(docs) if len(dd.page_content.strip())>=120]
    if name.endswith(".docx"):
        docs = Docx2txtLoader(path).load()
        for d in docs: d.metadata = {"source": os.path.basename(path)}
        rec = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        return [dd for dd in rec.split_documents(docs) if len(dd.page_content.strip())>=120]
    return []

def build_index(kb_dir: str, emb) -> Optional[FAISS]:
    if not os.path.isdir(kb_dir):
        st.error(f"Dossier KB introuvable : {kb_dir}"); return None
    files = [os.path.join(kb_dir,f) for f in os.listdir(kb_dir)
             if f.lower().endswith((".md",".txt",".pdf",".docx"))]
    if not files:
        st.error("Aucun fichier supporté dans la KB."); return None

    all_docs = []
    for p in sorted(files):
        try: all_docs += load_docs_from_file(p)
        except Exception as e: st.warning(f"Ignore {os.path.basename(p)} : {e}")

    if not all_docs:
        st.error("Aucun document utilisable après split."); return None

    vdb = FAISS.from_documents(all_docs, emb)
    vdb.save_local(INDEX_PATH)
    bm25 = BM25Retriever.from_documents(all_docs); bm25.k = int(TOP_K)
    st.session_state["bm25"] = bm25
    st.session_state["all_docs"] = all_docs
    return vdb

@st.cache_resource(show_spinner=False)
def load_or_build_index_cached(kb_dir: str, index_path: str):
    emb = ensure_embeddings()
    faiss_idx, faiss_pkl = f"{index_path}.faiss", f"{index_path}.pkl"
    if os.path.exists(faiss_idx) and os.path.exists(faiss_pkl):
        try:
            vdb = FAISS.load_local(index_path, emb, allow_dangerous_deserialization=True)
            # reconstruire bm25 rapidement
            build_index(kb_dir, emb)
            return vdb
        except Exception:
            pass
    return build_index(kb_dir, emb)

vectordb = load_or_build_index_cached(KB_DIR, INDEX_PATH)
st.session_state["vectordb"] = vectordb


# =========================
#   Retrieval (fusion simple)
# =========================
def similarity_search_with_scores(query: str, k: int):
    vdb = st.session_state.get("vectordb")
    if vdb is None: return []
    if hasattr(vdb, "similarity_search_with_relevance_scores"):
        pairs = vdb.similarity_search_with_relevance_scores(query, k=k)
        # LangChain peut retourner (doc, score) ou (score, doc) selon version
        out=[]
        for a,b in pairs:
            if hasattr(a,"page_content"): out.append((float(b), a))
            else: out.append((float(a), b))
        out.sort(key=lambda x:x[0], reverse=True)
        return out
    docs = vdb.similarity_search(query, k=k)
    return [(0.5,d) for d in docs]

def bm25_search(query: str, k: int):
    bm25 = st.session_state.get("bm25")
    if not bm25: return []
    docs = bm25.get_relevant_documents(query)[:k]
    scored=[]
    toks = [t for t in re.findall(r"\w+", query.lower()) if len(t)>2]
    for d in docs:
        tx = (d.page_content or "").lower()
        hits = sum(tx.count(t) for t in toks)
        s = min(1.0, 0.15 + 0.07*hits)
        scored.append((s,d))
    scored.sort(key=lambda x:x[0], reverse=True)
    return scored

def merge_scores(vec_hits, kw_hits, alpha=ALPHA, k_final=TOP_K):
    pool={}
    def add(s,d):
        key=(d.metadata.get("source",""), (d.page_content or "")[:120])
        if key in pool: pool[key]=(max(pool[key][0],s), d)
        else: pool[key]=(s,d)
    for s,d in vec_hits: add(s*alpha, d)
    for s,d in kw_hits:  add(s*(1.0-alpha), d)
    merged=list(pool.values()); merged.sort(key=lambda x:x[0], reverse=True)
    return merged[:int(k_final)]

def rerank_hits(query, hits, top_n):
    if not HAS_RERANKER or not hits: return hits[:top_n]
    pairs=[(query, d.page_content) for _,d in hits]
    scores=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict(pairs)
    mixed=[]
    for (old, d), s2 in zip(hits, scores):
        mixed.append( (0.7*float(s2)+0.3*float(old), d) )
    mixed.sort(key=lambda x:x[0], reverse=True)
    return mixed[:top_n]


# =========================
#   Vision — 2 passes
# =========================
IMAGE_SCHEMA_KEYS = [
    "panels_signs","road_markings","signage_language_script","alphabet",
    "license_plates","driving_side","bollards_guardrails","utility_poles",
    "buildings_style","climate_vegetation","terrain","road_surface",
    "vehicles_hints","flags_symbols","colors_dominant","other_unique","confidence",
]
ENUMS = {
    "driving_side": ["left","right","unknown"],
    "alphabet": ["latin","cyrillic","arabic","hebrew","greek","devanagari","tibetan","thai","lao","khmer","burmese","georgian","armenian","hangul","han","katakana","hiragana","unknown"],
    "license_plates": ["red","yellow","white","black","blue","green","two-tone","unknown"],
    "panels_signs": ["triangle-yellow","triangle-white","circle-red","circle-blue","square-blue","rectangle-blue","rectangle-green","rectangle-white","warning-yellow-diamond","none","unknown"],
    "road_markings": ["centerline-yellow","centerline-white","edge-white","no-marking","zebra-crossing","unknown"],
    "bollards_guardrails": ["metal-guardrail","concrete-blocks","plastic-bollards","wood-posts","none","unknown"],
    "utility_poles": ["wood","metal","concrete","none","unknown"],
    "buildings_style": ["bhutanese","japanese","korean","chinese","soviet","colonial","arabic-maghreb","gulf-modern","european","south-asian","southeast-asian","latin-american","african","unknown"],
    "climate_vegetation": ["arid","semi-arid","temperate","tropical","subtropical","alpine","unknown"],
    "terrain": ["flat","hilly","mountainous","coastal","valley","plateau","unknown"],
    "road_surface": ["asphalt","concrete","gravel","dirt","paving-stones","unknown"],
    "vehicles_hints": ["small-hatchbacks","pickup-suv","motorbikes","minivans","buses","none","unknown"],
    "flags_symbols": ["national-flag","regional-flags","religious-flags","none","unknown"],
    "colors_dominant": ["gray","brown","green","yellow","blue","red","white","mixed","unknown"],
}

def encode_img_b64(file) -> str:
    img = Image.open(file).convert("RGB")
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=96, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _normalize_and_validate(data: Dict[str,Any]) -> Dict[str,Any]:
    norm={}
    for k in IMAGE_SCHEMA_KEYS:
        v = data.get(k, "unknown")
        if k=="confidence":
            try: c=float(v)
            except: c=0.0
            norm["confidence"]=max(0.0, min(1.0, c)); continue
        if isinstance(v,str): v=[v.strip()] if v.strip() else ["unknown"]
        elif isinstance(v,list): v=[str(x).strip() for x in v if str(x).strip()] or ["unknown"]
        else: v=["unknown"]
        if k in ENUMS:
            allowed=set(ENUMS[k]); out=[]; seen=set()
            for x in v:
                x = x if x in allowed else "unknown"
                if x not in seen:
                    seen.add(x); out.append(x)
                if len(out)>=3: break
            v=out
        else:
            v=v[:3]
        norm[k]=v
    return norm

def vision_describe(img_file) -> str:
    """Étape 1 : description libre de l’image par le modèle vision."""
    try:
        import ollama
    except Exception:
        return ""
    b64 = encode_img_b64(img_file)
    sys = (
        "Tu es un expert GeoGuessr. Décris UNIQUEMENT ce qui est visible : "
        "panneaux (forme/couleur), marquages au sol, couleur des plaques, sens de conduite, "
        "langues/écritures visibles, style des bâtiments (ex. bhutanese), poteaux/bollards, climat/relief, véhicules, drapeaux."
    )
    usr = "Donne des phrases courtes, séparées par des points-virgules. Pas d'invention."
    try:
        r = ollama.chat(
            model=st.session_state.get("VISION_MODEL","llava:7b"),
            messages=[
                {"role":"system","content":sys},
                {"role":"user","content":usr,"images":[b64]}
            ],
            options={"temperature":0, "num_ctx":8192}
        )
        return r.get("message",{}).get("content","").strip()
    except Exception:
        return ""

def classify_description_to_json(description: str) -> Dict[str,Any]:
    """Étape 2 : classification par LLM texte → JSON contraint."""
    llm = ensure_llm(LLM_MODEL)
    if llm is None or not description:
        # renvoie des unknown par défaut
        return {k: (0.0 if k=="confidence" else ["unknown"]) for k in IMAGE_SCHEMA_KEYS}
    enums_str = "\n".join([f"- {k}: {', '.join(v)}" for k,v in ENUMS.items()])
    schema_example = {
        "panels_signs":["triangle-yellow"],"road_markings":["edge-white"],"signage_language_script":["latin"],
        "alphabet":["tibetan"],"license_plates":["red"],"driving_side":["left"],"bollards_guardrails":["concrete-blocks"],
        "utility_poles":["metal"],"buildings_style":["bhutanese"],"climate_vegetation":["alpine"],"terrain":["hilly"],
        "road_surface":["asphalt"],"vehicles_hints":["small-hatchbacks"],"flags_symbols":["religious-flags"],
        "colors_dominant":["gray"],"other_unique":["unknown"],"confidence":0.7
    }
    prompt = (
        "<<SYS>>Tu convertis une description d'image GeoGuessr en JSON **strict** avec ces clés EXACTES :\n"
        f"{IMAGE_SCHEMA_KEYS}\n"
        "Règles :\n"
        "- chaque clé (sauf 'confidence') contient une LISTE de 1 à 3 valeurs concises.\n"
        "- choisis UNIQUEMENT parmi ces valeurs autorisées quand elles existent :\n"
        f"{enums_str}\n"
        "- si incertain : 'unknown'.\n"
        f"- exemple de format JSON (juste le format) : {json.dumps(schema_example, ensure_ascii=False)}\n"
        "Ne retourne **que** l'objet JSON, sans aucun texte autour.<</SYS>>\n\n"
        f"Description à convertir :\n{description}\n\n"
        "Rends uniquement le JSON :"
    )
    out = llm.invoke(prompt)
    try:
        data = json.loads(out)
    except Exception:
        # tentative extraction { ... }
        m = re.search(r"\{.*\}", out, flags=re.DOTALL)
        if not m: data = {}
        else:
            try: data = json.loads(m.group(0))
            except: data = {}
    return _normalize_and_validate(data)

def vision_extract_clues(img_file) -> Dict[str,Any]:
    """Pipeline vision robuste : description libre -> classification JSON -> normalisation."""
    desc = vision_describe(img_file)
    clues = classify_description_to_json(desc)
    # petit secours : si presque tout unknown, on ré-essaie une 2e description (parfois ça aide)
    unknowns = sum(1 for k in IMAGE_SCHEMA_KEYS if k!="confidence" and clues.get(k,["unknown"])==["unknown"])
    if unknowns >= 12:
        desc2 = vision_describe(img_file)
        if desc2 and desc2 != desc:
            clues = classify_description_to_json(desc2)
    return clues

def clues_to_query_text(clues: Dict[str, Any]) -> str:
    def j(k):
        v = clues.get(k, [])
        if isinstance(v, list): return ", ".join(v)
        return str(v)
    parts=[]
    add=parts.append
    for k, label in [
        ("panels_signs","Panneaux"), ("road_markings","Marquages"),
        ("signage_language_script","Langue/écriture"), ("alphabet","Alphabet"),
        ("license_plates","Plaques"), ("driving_side","Conduite"),
        ("bollards_guardrails","Bollards/Guardrails"), ("utility_poles","Poteaux"),
        ("buildings_style","Bâtiments"), ("climate_vegetation","Climat/Nature"),
        ("terrain","Relief"), ("road_surface","Chaussée"),
        ("vehicles_hints","Véhicules"), ("flags_symbols","Drapeaux/Symboles"),
        ("colors_dominant","Couleurs"), ("other_unique","Autres"),
    ]:
        s=j(k);
        if s and s!="unknown": add(f"{label}: {s}")
    parts.append("Identifier le pays le plus probable.")
    return " | ".join(parts)


# =========================
#   RAG / Fallback
# =========================
SYSTEM_RAG = (
    "Tu es GeoCoach. Réponds uniquement à partir du CONTEXTE fourni (extraction stricte). "
    "Interprétation **tolérante** des quantificateurs : « tous/toutes/100%/jamais/uniquement » "
    "peuvent vouloir dire « la majorité/la plupart/presque tous/quasi jamais/généralement »."
)
SYSTEM_FALLBACK = (
    "Tu es GeoCoach. Fournis des heuristiques générales utiles (panneaux, circulation, langues, paysages, bollards, métas). "
    "Sois précis mais évite d'affirmer des faits non sûrs."
)

def rag_answer(question: str, hits: List[Tuple[float,Any]]) -> str:
    llm = ensure_llm(LLM_MODEL)
    if llm is None: return "LLM indisponible."
    ctx = "\n\n---\n".join(
        [f"[{s:.2f}] ({os.path.basename((d.metadata or {}).get('source','unknown'))})\n{d.page_content.strip()}"
         for s,d in hits if d.page_content and len(d.page_content.strip())>=80]
    )
    prompt = f"<<SYS>>{SYSTEM_RAG}<</SYS>>\nCONTEXTE:\n{ctx}\n\nQUESTION:\n{question}\n\nRéponse extraite :"
    return llm.invoke(prompt)

def fallback_answer(question: str) -> str:
    llm = ensure_llm(LLM_MODEL)
    if llm is None: return "LLM indisponible."
    return llm.invoke(f"<<SYS>>{SYSTEM_FALLBACK}<</SYS>>\nQuestion : {question}\nRéponse :")


# =========================
#   UI
# =========================
with st.expander("🔎 Diagnostic KB"):
    if os.path.isdir(KB_DIR):
        fs=[f for f in os.listdir(KB_DIR) if f.lower().endswith((".md",".txt",".pdf",".docx"))]
        if fs:
            for f in sorted(fs):
                p=os.path.join(KB_DIR,f)
                st.write(f"- {f} — {os.path.getsize(p)} octets")
        else:
            st.info("Aucun fichier supporté dans kb/.")
    else:
        st.info(f"Dossier {KB_DIR} inexistant.")

if st.button("🔁 Reconstruire l’index"):
    v = build_index(KB_DIR, ensure_embeddings())
    st.session_state["vectordb"]=v
    st.success("Index reconstruit.")

st.divider()

st.subheader("💬 Question (texte)")
question = st.text_area("Exemple : « Panneaux triangulaires jaunes + toits bhoutanais ? »", height=100)

st.subheader("🖼️ Image (optionnel) → indices → requête KB")
img_file = st.file_uploader("Image (JPG/PNG)", type=["jpg","jpeg","png"])
if img_file:
    st.image(img_file, caption="Image fournie", use_container_width=True)

def answer_question(q: str):
    if not q.strip():
        st.warning("Saisis une question."); return
    if st.session_state.get("vectordb") is None:
        st.info("Index absent. Reconstruisez-le d’abord."); return

    vec = similarity_search_with_scores(q, int(TOP_K))
    kw  = bm25_search(q, int(TOP_K))
    hits = merge_scores(vec, kw, ALPHA, TOP_K)
    overlap = 0
    if USE_RERANK: hits = rerank_hits(q, hits, int(TOP_K))

    if not hits:
        st.info("Pas de passage pertinent. Fallback LLM.")
        st.success(fallback_answer(q)); return

    best = float(hits[0][0])
    st.write(f"Meilleur score : **{best:.2f}** (seuil={THRESHOLD:.2f})")

    ok = True
    if REQUIRE_OVERLAP and overlap==0: ok=False
    if best < HARD_MIN: ok=False

    if ok and best>=THRESHOLD:
        st.success(rag_answer(q, hits))
        with st.expander("📚 Passages (top-k)"):
            for s,d in hits:
                st.markdown(f"- **{s:.2f}** — _{os.path.basename((d.metadata or {}).get('source','unknown'))}_")
                st.write(d.page_content)
    else:
        st.info("Contexte jugé insuffisant → fallback.")
        st.success(fallback_answer(q))

col1,col2=st.columns(2)
with col1:
    if st.button("Envoyer (texte)", type="primary"):
        answer_question(question)

with col2:
    if st.button("Analyser l’image → interroger la KB") and img_file is not None:
        clues = vision_extract_clues(img_file)
        st.caption("Indices extraits (structurés)"); st.json(clues)
        q_from_img = clues_to_query_text(clues)
        st.caption("Requête dérivée de l’image :"); st.code(q_from_img)
        answer_question(q_from_img)

st.divider()
