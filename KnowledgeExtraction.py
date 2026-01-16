import os
import re
import json
import math
import numpy as np
from neo4j import GraphDatabase
from openai import OpenAI

# =========================
# Qwen Config
# =========================
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY = "your key"

LLM_MODEL = "qwen3-max"
EMBED_MODEL = "text-embedding-v4"

MEMORY_PATH = "memory_clusters.json"
TOP_K_EXAMPLES = 5


# ======================================================
# 工具函数：向量 & 相似度
# ======================================================
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


# ======================================================
# Knowledge Extraction Agent
# ======================================================
class KnowledgeExtractionAgent:

    def __init__(
        self,
        neo4j_uri,
        neo4j_auth,
        qwen_base_url,
        qwen_api_key,
        llm_model=LLM_MODEL
    ):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=neo4j_auth)

        self.qwen = OpenAI(
            base_url=qwen_base_url,
            api_key=qwen_api_key
        )

        self.llm_model = llm_model

        # ===== 加载 memory clusters =====
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            self.memory = json.load(f)

        self.ontology = {
            "entity_types": [
                "Literature",
                "ScientificExperiment",
                "ResearchQuestion",
                "ExperimentalMethod",
                "ExperimentalStep",
                "ExperimentalElement",
                "ExperimentalResults",
                "Picture",
                "Table",
                "Formula"
            ],
            "relation_types": [
                "CONTAIN",
                "HAS_METHOD",
                "HAS_PROCEDURE",
                "HAS_SUBSEQUENT_STEP",
                "HAS_ELEMENT",
                "PRODUCE",
                "SOLVE"
            ]
        }

        self.SCHEMA_TEXT = """
                    Node labels:
                    - Literature: scientific paper or article
                    - ScientificExperiment: a concrete scientific experiment described in the paper
                    - ResearchQuestion: research problem or question addressed
                    - ExperimentalPlan: experimental design or plan
                    - ExperimentalMethod: specific method used in the plan
                    - ExperimentalStep: procedural step in an experiment
                    - ExperimentalElement: materials or components used
                    - ExperimentalResults: quantitative or qualitative results
                    - Picture: figure or image in the paper
                    - Table: table in the paper
                    - Formula: mathematical or physical formula

                    Relationship types:
                    - CONTAIN (Literature → Picture/Table/Formula/ScientificExperiment, ScientificExperiment → Question/Plan)
                    - HAS_METHOD (ExperimentalPlan → ExperimentalMethod)
                    - HAS_PROCEDURE (ExperimentalPlan → ExperimentalStep)
                    - HAS_SUBSEQUENT_STEP (ExperimentalStep → ExperimentalStep)
                    - HAS_ELEMENT (ExperimentalPlan → ExperimentalElement)
                    - SOLVE (ExperimentalPlan → ResearchQuestion)
                    - PRODUCE (ExperimentalPlan → ExperimentalResults)
                    """

    # -------------------------------
    # Embedding
    # -------------------------------
    def embed_text(self, text: str):
        response = self.qwen.embeddings.create(
            model=EMBED_MODEL,
            input=text,
            encoding_format="float"
        )
        return response.data[0].embedding

    # -------------------------------
    # Few-shot 选择（核心）
    # -------------------------------
    def select_fewshot_examples(self, md_text: str):
        query_emb = self.embed_text(md_text[:4000])

        scored = []
        for item in self.memory:
            if "text" not in item:
                continue
            emb = self.embed_text(item["text"][:2000])
            sim = cosine_similarity(query_emb, emb)
            scored.append((sim, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:TOP_K_EXAMPLES]]

    # -------------------------------
    # MD 读取
    # -------------------------------
    @staticmethod
    def read_md(md_path: str) -> str:
        with open(md_path, "r", encoding="utf-8") as f:
            return f.read()

    # -------------------------------
    # LaTeX 清洗
    # -------------------------------
    def clean_latex(self, text: str) -> str:
        """
        Clean LaTeX expressions in LLM output BEFORE json.loads
        """

        if not isinstance(text, str):
            return text

        # ===== 移除数学环境符号 =====
        text = re.sub(r"\$\$(.*?)\$\$", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"\$(.*?)\$", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"\\\[(.*?)\\\]", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"\\\((.*?)\\\)", r"\1", text, flags=re.DOTALL)

        # ===== \frac{a}{b} → a/b =====
        text = re.sub(
            r"\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}",
            r"\1/\2",
            text
        )

        # ===== 常见符号 =====
        replacements = {
            r"\\alpha": "alpha",
            r"\\beta": "beta",
            r"\\gamma": "gamma",
            r"\\mu": "mu",
            r"\\sigma": "sigma",
            r"\\pm": "±",
            r"\\times": "×",
            r"\\cdot": "·",
            r"\\leq": "≤",
            r"\\geq": "≥",
            r"\\neq": "≠",
            r"\\rightarrow": "→",
            r"\\left": "",
            r"\\right": "",
        }

        for k, v in replacements.items():
            text = re.sub(k, v, text)

        # ===== 清理残余反斜杠（JSON 杀手）=====
        text = re.sub(r"\\", "", text)

        return text

    # -------------------------------
    # Stage I：实体抽取（带 few-shot）
    # -------------------------------
    def stage1_entity_extraction(self, md_text):
        examples = self.select_fewshot_examples(md_text)

        fewshot_text = ""
        for ex in examples:
            fewshot_text += f"""
[EXAMPLE]
Text:
{ex["text"]}

Entities:
{json.dumps(ex.get("entities", []), ensure_ascii=False)}
"""

        prompt = f"""
You are a scientific knowledge extraction system.

Extract entities and relationships from the input text
and structure them as a property graph.


Rules:
- Do NOT hallucinate.
- Use only explicit information from the text.
- Assign a unique string ID to each node.
- Reuse IDs when defining relationships.
- Return empty JSON if nothing is found.

{fewshot_text}

Allowed entity types:
{self.ontology["entity_types"]}

Schema:
{self.SCHEMA_TEXT}

Return JSON only:
[
  {{
    "entity": "...",
    "type": "..."
  }}
]

Text:
{md_text}
"""

        response = self.qwen.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        clean = self.clean_latex(response.choices[0].message.content)
        return json.loads(self._extract_json(clean))

    # -------------------------------
    # Stage II：关系抽取（带 few-shot）
    # -------------------------------
    def stage2_relation_extraction(self, md_text, entities):
        examples = self.select_fewshot_examples(md_text)

        fewshot_text = ""
        for ex in examples:
            fewshot_text += f"""
[EXAMPLE]
Entities:
{json.dumps(ex.get("entities", []), ensure_ascii=False)}

Relations:
{json.dumps(ex.get("triples", []), ensure_ascii=False)}
"""

        prompt = f"""
You are a scientific relation extraction system.

{fewshot_text}

Allowed relations:
{self.ontology["relation_types"]}

Schema:
{self.SCHEMA_TEXT}

Return JSON only:
[
  ["Subject", "Relation", "Object"]
]

Text:
{md_text}

Entities:
{entities}
"""

        response = self.qwen.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        clean = self.clean_latex(response.choices[0].message.content)
        return json.loads(self._extract_json(clean))

    # -------------------------------
    # 单篇运行
    # -------------------------------
    def run_on_md(self, md_path):
        md_text = self.read_md(md_path)

        entities = self.stage1_entity_extraction(md_text)
        triples = self.stage2_relation_extraction(md_text, entities)

        return {
            "entities": entities,
            "triples": triples
        }

    @staticmethod
    def _extract_json(text):
        start = text.find("[")
        end = text.rfind("]")
        return text[start:end + 1]

    def close(self):
        self.driver.close()


# ======================================================
# 主入口
# ======================================================
if __name__ == "__main__":

    agent = KnowledgeExtractionAgent(
        neo4j_uri="neo4j://localhost:7687",
        neo4j_auth=("neo4j", "12345678"),
        qwen_base_url=QWEN_BASE_URL,
        qwen_api_key=QWEN_API_KEY
    )

    BASE_DIR = r"D:\work\crawl4ai\mineru_results"
    OUT_DIR = "result1"
    os.makedirs(OUT_DIR, exist_ok=True)

    all_results = {}

    for paper_name in os.listdir(BASE_DIR):
        md_path = os.path.join(BASE_DIR, paper_name, "full.md")
        if not os.path.exists(md_path):
            continue

        try:
            print(f"Processing {paper_name}")
            all_results[paper_name] = agent.run_on_md(md_path)
        except Exception as e:
            print(f"{paper_name} failed: {e}")

    with open(os.path.join(OUT_DIR, "papers_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    agent.close()
