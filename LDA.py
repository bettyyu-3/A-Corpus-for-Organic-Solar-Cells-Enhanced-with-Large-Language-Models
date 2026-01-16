from neo4j import GraphDatabase
from gensim import corpora, models
import json
import math

# =========================
# Neo4j
# =========================
driver = GraphDatabase.driver(
    "neo4j://localhost:7687",
    auth=("neo4j", "12345678")
)

# =========================
# Utils
# =========================
def normalize_token(x):
    if x is None:
        return None
    if isinstance(x, float):
        if math.isnan(x):
            return None
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        x = x.strip()
        return x if x else None
    return str(x)

def add_prefix(prefix, value):
    v = normalize_token(value)
    if v:
        return f"{prefix}{v}"
    return None


# =========================
# Step 1: Fetch documents
# =========================
def fetch_documents():
    cypher = """
    MATCH (l:Literature)
    OPTIONAL MATCH (l)-[:CONTAIN]->(e:ScientificExperiment)
    OPTIONAL MATCH (e)-[:CONTAIN]->(q:ResearchQuestion)
    OPTIONAL MATCH (e)-[:CONTAIN]->(p:ExperimentalPlan)
    OPTIONAL MATCH (p)-[:HAS_METHOD]->(m:ExperimentalMethod)
    OPTIONAL MATCH (p)-[:HAS_ELEMENT]->(el:ExperimentalElement)
    OPTIONAL MATCH (p)-[:HAS_PROCEDURE]->(:ExperimentalStep)-[:HAS_SUBSEQUENT_STEP]->(s:ExperimentalStep)
    OPTIONAL MATCH (p)-[:PRODUCE]->(r:ExperimentalResults)
    WITH l.ut AS ut,
         collect(DISTINCT q.content) AS questions,
         collect(DISTINCT e.principle) + collect(DISTINCT e.target) AS experiments,
         collect(DISTINCT m.type) AS method_types,
         collect(DISTINCT m.description) AS method_descs,
         collect(DISTINCT el.composition) + collect(DISTINCT el.name) AS elements,
         collect(DISTINCT el.composition) AS compositions,
         collect(DISTINCT s.name) AS steps,
         collect(DISTINCT r.description) AS results
    RETURN ut, questions, experiments, method_types, method_descs,
           elements, compositions, steps, results
    """

    documents = []
    records = []

    with driver.session() as session:
        for rec in session.run(cypher):
            tokens = []

            def add_all(prefix, xs):
                for x in xs:
                    t = add_prefix(prefix, x)
                    if t:
                        tokens.append(t)

            add_all("QUESTION::", rec["questions"])
            add_all("EXPERIMENT::", rec["experiments"])
            add_all("METHOD::", rec["method_types"])
            add_all("METHOD_DESC::", rec["method_descs"])
            add_all("ELEMENT::", rec["elements"])
            add_all("COMPOSITION::", rec["compositions"])
            add_all("STEP::", rec["steps"])
            add_all("RESULT::", rec["results"])

            if tokens:
                documents.append(tokens)
                records.append({
                    "ut": rec["ut"],
                    "tokens": tokens
                })

    return documents, records


# =========================
# Step 2: LDA
# =========================
documents, records = fetch_documents()

dictionary = corpora.Dictionary(documents)
corpus = [dictionary.doc2bow(doc) for doc in documents]

lda = models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=8,
    passes=20,
    random_state=42
)

print("======= Topics =======")
for i, topic in lda.print_topics(num_words=10):
    print(f"Topic {i}: {topic}")


# =========================
# Step 3: Build memory
# =========================
def build_memory(records, lda, dictionary):
    memory = {}

    for rec in records:
        bow = dictionary.doc2bow(rec["tokens"])
        topic_id = max(lda.get_document_topics(bow), key=lambda x: x[1])[0]
        topic_id = str(topic_id)

        if topic_id not in memory:
            memory[topic_id] = {
                "topic": f"topic_{topic_id}",
                "examples": {
                    "stage1": [],
                    "stage2": []
                }
            }

        # ---------- Stage I ----------
        stage1_output = []
        for t in rec["tokens"]:
            if "::" in t:
                etype, value = t.split("::", 1)
                stage1_output.append({
                    "entity": t,
                    "type": etype
                })

        memory[topic_id]["examples"]["stage1"].append({
            "text": " ".join(rec["tokens"]),
            "output": stage1_output
        })

        # ---------- Stage II ----------
        # 简化：同一 Plan 内共现关系
        triples = []
        for t in rec["tokens"]:
            if t.startswith("METHOD::"):
                triples.append([
                    "ExperimentalPlan::ExperimentalPlan",
                    "HAS_METHOD",
                    f"ExperimentalMethod::{t.split('::',1)[1]}"
                ])
            if t.startswith("RESULT::"):
                triples.append([
                    "ExperimentalPlan::ExperimentalPlan",
                    "PRODUCE",
                    f"ExperimentalResults::{t.split('::',1)[1]}"
                ])

        if triples:
            memory[topic_id]["examples"]["stage2"].append({
                "triples": triples
            })

    return memory


# =========================
# Step 4: Save
# =========================
memory = build_memory(records, lda, dictionary)

with open("memory_clusters.json", "w", encoding="utf-8") as f:
    json.dump(memory, f, ensure_ascii=False, indent=2)

print("memory_clusters.json generated")
