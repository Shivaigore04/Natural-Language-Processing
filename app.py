"""Simple web interface:  streamlit run app.py"""
import streamlit as st

from src.accuracy import similar_accuracy
from src.common import CONFIG, ROOT
from src.index import Store
from src.memory import Memory
from src.pipeline import Pipeline
from src.retrieve import STRATEGIES, resolve, search

STORE = ROOT / "store"
ICONS = {"supported": st.success, "conflicting": st.error, "explained_difference": st.warning, "abstained": st.info}
SAMPLES = ["Under which law is the collaboration agreement of Anixa Biosciences, Inc. to be interpreted?",
           "Who are the parties to the collaboration agreement of Anixa Biosciences, Inc.?",
           "Which law governs the license agreement of NMF Senior Loan Fund I, Inc.?",
           "Which agreements are governed by New York law?"]

st.set_page_config(page_title="Contract Investigation", layout="wide")
st.title("Contract Investigation System")
st.caption("Answers are taken from the documents you load. Check the cited source before relying on them; "
           "this is not legal advice.")

@st.cache_resource(show_spinner="Loading models and documents...")
def get_store():
    return Store.load(STORE)

store = get_store()

# session state: one memory per browser tab, lost when the page is reloaded
if "memory" not in st.session_state:
    st.session_state.memory = Memory()
memory = st.session_state.memory

def show(result):
    """One answer with its facts, conflicts, reasoning steps and evidence."""
    ICONS.get(result["status"], st.info)(result["answer"])
    similar = similar_accuracy(result)
    first, a, b, c = st.columns(4)
    first.metric("Accuracy of similar answers", f"{100 * similar[0] / similar[1]:.0f}%" if similar else "not measured")
    a.metric("Status", result["status"].replace("_", " "))
    b.metric("Uncertainty", result.get("uncertainty", "-"))
    c.metric("Detected clause type", result.get("intent", "-"))
    st.caption(f"Accuracy: in the evaluation, {similar[0]} of {similar[1]} answers of this kind were right. This is not a "
               "guarantee for this answer." if similar else
               "Accuracy: fewer than 10 answers of this kind were tested, so no percentage is shown.")

    left, right = st.columns(2)
    with left:
        st.subheader("Supported facts")
        for fact in result["facts"]:
            mark = "✅ verified" if fact["verification"]["supported"] else "⚠️ not verified"
            st.markdown(f"**{fact['statement'][:400]}**")
            st.caption(f"{mark} · source: {fact['source']} · passage {fact['chunk']}")
        if not result["facts"]:
            st.write("None.")
        st.subheader("Conflicting evidence")
        for conflict in result["conflicts"]:
            st.markdown(f"**{'Genuine contradiction' if conflict['type'] == 'genuine' else 'Explained difference'}**: "
                        f"{conflict['reason']}")
            for value in conflict["values"]:
                st.markdown(f"- {value['value'][:100]} ({value['source']}): _{value['quote'][:300]}_")
        if not result["conflicts"]:
            st.write("None found.")
    with right:
        for title, key in (("Inferences", "inferences"), ("Missing information", "missing"), ("Reasoning steps", "plan")):
            st.subheader(title)
            st.markdown("\n".join(f"- {x}" for x in result[key]) or "None.")
    st.subheader("Evidence passages")
    for passage in result["evidence"]:
        with st.expander(f"{passage['source']} · passage {passage['chunk']}"):
            st.write(passage["text"])

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add contracts", accept_multiple_files=True,
                               type=["txt", "md", "pdf", "docx", "html", "json", "eml", "csv"])
    if uploads and st.button("Add to collection", type="primary"):
        for file in uploads:
            try:
                report = store.add(file.name, file.getvalue())
                note = f" of {report['of']}" if report.get("of") else ""
                st.write(f"{file.name}: **{report['status'].replace('_', ' ')}**{note}")
            except Exception as error:
                st.error(f"{file.name}: {error}")
        store.save(STORE)
    if st.button("Load sample collection (47 documents)"):
        bar = st.progress(0.0, "Processing...")
        files = sorted((ROOT / "data/corpus_dev").iterdir())
        for i, path in enumerate(files):
            store.add(path.name, path.read_bytes())
            bar.progress((i + 1) / len(files), path.name[:40])
        store.save(STORE)
        st.rerun()
    if st.button("Empty the collection"):
        for name in ("store.json", "arrays.npz"):
            (STORE / name).unlink(missing_ok=True)
        get_store.clear()
        memory.clear()
        st.rerun()
    st.metric("Documents", len(store.docs))
    st.metric("Passages", len(store.chunks))

ask, compare, documents = st.tabs(["Ask", "Compare retrieval", "Documents and entities"])

with ask:
    st.caption("You can ask follow-up questions: after a question about a contract, try \"And when does it end?\"")
    strategy = st.selectbox("Retrieval strategy", ["adaptive", "rerank", "hybrid", "bm25", "dense"])
    with st.form("question_form", clear_on_submit=True):
        typed = st.text_input("Your question")
        submitted = st.form_submit_button("Ask", type="primary")
    st.caption("Example questions (for the sample collection)")
    query = typed.strip() if submitted else ""
    for sample in SAMPLES:
        if st.button(sample, type="tertiary"):
            query = sample
    if query:
        with st.spinner("Searching the contracts..."):
            memory.ask(query, Pipeline(store), strategy)

    if memory.turns:
        left, right = st.columns([4, 1])
        topic = f"{memory.contract} · last clause type: {memory.clause_type}" if memory.contract else "no contract yet"
        left.caption(f"Memory: {topic}")
        right.button("Clear chat", on_click=memory.clear)
        latest = memory.turns[-1]
        st.subheader(latest["query"])
        if latest["understood"]:
            st.info(f"Follow-up understood as: {latest['understood']}")
        if latest["unlinked"]:
            st.warning("This question could not be linked to the last contract, so all contracts were searched. "
                       "Name the contract to be sure.")
        show(latest["result"])
    if len(memory.turns) > 1:
        st.subheader("Earlier in this chat")
        for turn in reversed(memory.turns[:-1]):
            with st.expander(turn["query"]):
                if turn["understood"]:
                    st.caption(f"Follow-up understood as: {turn['understood']}")
                st.write(turn["result"]["answer"])

with compare:
    question = st.text_input("Question", key="compare_query")
    chosen = st.multiselect("Strategies", STRATEGIES, default=["bm25", "dense", "hybrid", "adaptive"])
    inside = st.checkbox("Search only inside the contract named in the question", value=True)
    if question and chosen and store.docs:
        pipe = Pipeline(store)
        category = pipe.intent(question)
        groups = resolve(question, store)
        ids = store.chunk_ids(groups[0]) if inside and groups else None
        st.caption(f"Detected clause type: {category or 'open question'}")
        for column, name in zip(st.columns(len(chosen)), chosen):
            column.subheader(name)
            for rank, i in enumerate(search(store, question, name, category, ids, CONFIG["top_k"]), 1):
                chunk = store.chunks[i]
                column.markdown(f"**{rank}. passage {i}**")
                column.caption(store.docs[chunk["doc"]]["name"])
                column.write(chunk["text"][:300] + "...")

with documents:
    st.dataframe([{"file": d["name"], "format": d["format"], "type": d["type"], "parties": "; ".join(d["parties"]),
                   "agreement date": d["date"], "governing law": d["jurisdiction"],
                   "near-duplicate of": ", ".join(d["near_duplicate_of"]), "words": d["words"]} for d in store.docs],
                 width="stretch")
    if store.docs:
        picked = st.selectbox("Entities and relations of one document", [d["file"] for d in store.docs])
        doc = next(d for d in store.docs if d["file"] == picked)
        st.json(doc["entities"])
        st.dataframe([{"subject": s, "relation": r, "object": o} for s, r, o, f in store.relations() if f == picked],
                     width="stretch")
