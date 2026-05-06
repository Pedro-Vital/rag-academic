# 🧠 LangSmith Guide for AI Engineers (RAG Focus)

## 1. What LangSmith *Actually Is*

LangSmith is an **LLM observability + evaluation platform** designed to help you:

* Trace and debug LLM applications (chains, agents, RAG pipelines)
* Evaluate outputs systematically (offline + online)
* Manage datasets and experiments
* Improve system quality through iteration

Think of it as:

> **Datadog + experiment tracking + eval framework — but for LLM systems**

---

## 2. Why LangSmith Matters for RAG

RAG systems fail in subtle ways:

* Retrieval returns irrelevant chunks
* LLM hallucinates despite good context
* Prompt formatting breaks downstream reasoning
* Multi-step chains silently degrade quality

LangSmith solves this by giving you **full visibility into each step**.

### Without LangSmith:

```
User → LLM → Response ❌ (opaque)
```

### With LangSmith:

```
User
 → Retriever (docs, scores)
 → Prompt construction
 → LLM call
 → Output
 → Evaluation metrics
```

---

## 3. Core Concepts You Must Understand

### 3.1 Traces (Most Important Concept)

A **trace** is a full execution of your app.

Inside a trace:

* Inputs
* Outputs
* Intermediate steps (retriever, tools, chains)
* Metadata (latency, tokens, errors)

Think:

```
Trace = execution graph of your LLM pipeline
```

Each step is a **run**:

* LLM call
* Retriever call
* Tool usage

---

### 3.2 Runs

A **run** is a node inside a trace.

Types:

* `llm`
* `chain`
* `retriever`
* `tool`

Example structure:

```
Trace
 ├── Retriever Run
 ├── Prompt
 ├── LLM Run
 └── Output
```

---

### 3.3 Datasets

Datasets are **evaluation inputs**:

* Questions
* Expected answers
* Contexts (optional)

Used for:

* Benchmarking your RAG system
* Regression testing after changes

---

### 3.4 Evaluators

Evaluators score outputs.

Types:

* Heuristic (string match, regex)
* LLM-as-judge (most important in 2026)
* Custom functions

Examples:

* "Is answer grounded in context?"
* "Is answer correct?"
* "Did retrieval include relevant docs?"

---

### 3.5 Experiments

An **experiment** = running your system over a dataset.

Used to compare:

* Prompt versions
* Retriever configs
* Model choices

---

## 4. Minimal Setup

```bash
pip install langsmith
```

Set environment variables:

```python
import os

os.environ["LANGCHAIN_API_KEY"] = "your_key"
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "rag-study"
```

---

## 5. Instrumenting a RAG Pipeline

### Example: Basic RAG with tracing

```python
from langchain_openai import ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model="gpt-4.1")

retriever = FAISS.load_local("faiss_index", OpenAIEmbeddings()).as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

response = qa_chain.invoke({"query": "What is LangSmith?"})
```

👉 If tracing is enabled, LangSmith automatically logs:

* Retrieved documents
* Prompt
* LLM response
* Latency

---

## 6. Debugging RAG with LangSmith

### What you inspect in traces:

#### 1. Retrieval Quality

* Are documents relevant?
* Are top-k results correct?

#### 2. Prompt Construction

* Is context injected correctly?
* Is formatting broken?

#### 3. LLM Behavior

* Is it ignoring context?
* Is it hallucinating?

---

### Typical Debug Flow

```
Bad Answer →
   Check Retrieval →
      Bad docs? → Fix embeddings / chunking
      Good docs? →
         Check Prompt →
            Bad prompt? → Fix template
            Good prompt? →
               Model issue → switch model / add guardrails
```

---

## 7. Evaluation (Critical for 2026)

### 7.1 Create Dataset

```python
from langsmith import Client

client = Client()

dataset = client.create_dataset(
    dataset_name="rag-eval",
    description="RAG evaluation dataset"
)

client.create_example(
    inputs={"question": "What is RAG?"},
    outputs={"answer": "Retrieval Augmented Generation"},
    dataset_id=dataset.id
)
```

---

### 7.2 Run Evaluation

```python
from langsmith.evaluation import evaluate

def rag_pipeline(inputs):
    return qa_chain.invoke({"query": inputs["question"]})

results = evaluate(
    rag_pipeline,
    data=dataset,
    evaluators=["qa"]  # built-in or custom
)
```

---

## 8. LLM-as-Judge (Must Know)

This is the **dominant evaluation paradigm in 2026**.

Example evaluator:

```python
def correctness_evaluator(example, prediction):
    prompt = f"""
    Question: {example['question']}
    Ground truth: {example['answer']}
    Prediction: {prediction['result']}

    Is the prediction correct? Answer yes or no.
    """
    
    response = llm.invoke(prompt)
    return {"score": "yes" in response.content.lower()}
```

---

## 9. Advanced RAG Evaluation (What Matters)

You should evaluate:

### 1. Retrieval Quality

* Precision@k
* Recall@k
* Context relevance

### 2. Answer Quality

* Correctness
* Faithfulness (groundedness)
* Completeness

### 3. System Metrics

* Latency
* Token cost
* Failure rate

---

## 10. Experimentation Loop (Real Workflow)

This is the **core engineering loop**:

```
1. Build pipeline
2. Trace with LangSmith
3. Create dataset
4. Run evaluation
5. Analyze failures
6. Modify system
7. Re-run experiment
```

---

## 11. Common RAG Problems LangSmith Helps Solve

### Problem: Hallucination

→ Check if context was missing or ignored

### Problem: Bad retrieval

→ Inspect top-k documents

### Problem: Prompt drift

→ Compare prompt versions across experiments

### Problem: Agent failure

→ Trace tool usage step-by-step

---

## 12. Production Best Practices

### 1. Always Log Traces

Even in production (sample if needed)

### 2. Version Everything

* Prompts
* Models
* Retrievers

### 3. Maintain Eval Datasets

Continuously expand with real user queries

### 4. Use Regression Testing

Run evals before deploying changes

---
