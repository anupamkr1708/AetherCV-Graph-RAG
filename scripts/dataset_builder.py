import json
import random
import pandas as pd
from tqdm import tqdm

#  Import YOUR system (IMPORTANT)
from ai.ais import answer_pipeline_json
from ai.retrieval_system import retrieve_context


OUTPUT_PATH = "datasets/arxiv_dataset_v1.json"
TARGET_SIZE = 5000


# -----------------------------
# LOAD EXISTING CSV DATA
# -----------------------------
def load_csv_data(path):
    df = pd.read_csv(path)

    samples = []
    for _, row in df.iterrows():
        samples.append({
            "instruction": row["instruction"],
            "input": row["input"] if isinstance(row["input"], str) else "",
            "output": row["output"]
        })
    return samples


# -----------------------------
# GENERATE QUESTIONS FROM TEXT
# -----------------------------
def generate_questions(text):
    """
    Use LLM or simple heuristic to generate questions
    Replace this with your LLM call for better quality
    """
    questions = []

    sentences = text.split(".")
    for s in sentences[:3]:
        s = s.strip()
        if len(s) > 20:
            questions.append(f"What is described in: {s}?")

    return questions[:2]


# -----------------------------
# BUILD AIS-POWERED DATASET
# -----------------------------
def generate_ais_dataset(knowledge_base, num_samples=3500):

    dataset = []

    for item in tqdm(knowledge_base):

        text = item.get("text", "")
        if len(text) < 100:
            continue

        questions = generate_questions(text)

        for q in questions:
            try:
                #  Retrieve context using your system
                context = retrieve_context(q)

                #  Generate answer using AIS
                result = answer_pipeline_json(q)

                answer = result.get("answer", "")
                confidence = result.get("confidence", 0)

                #  QUALITY FILTER
                if len(answer) < 50:
                    continue
                if confidence < 0.6:
                    continue
                if "i don't know" in answer.lower():
                    continue

                dataset.append({
                    "instruction": "Answer the question using the provided research context",
                    "input": f"Question: {q}\n\nContext:\n{context}",
                    "output": answer
                })

                if len(dataset) >= num_samples:
                    return dataset

            except Exception as e:
                continue

    return dataset


# -----------------------------
# IMPROVE CSV DATA (ADD CONTEXT)
# -----------------------------
def improve_csv_data(csv_samples, max_samples=1500):

    improved = []

    for sample in tqdm(csv_samples[:max_samples]):

        question = sample["instruction"]

        try:
            context = retrieve_context(question)

            improved.append({
                "instruction": "Answer using the given research context",
                "input": f"Question: {question}\n\nContext:\n{context}",
                "output": sample["output"]
            })

        except:
            continue

    return improved


# -----------------------------
# MAIN BUILDER
# -----------------------------
def build_dataset(csv_path, knowledge_path):

    print("Loading CSV...")
    csv_data = load_csv_data(csv_path)

    print("Loading knowledge base...")
    knowledge_base = []
    with open(knowledge_path) as f:
        for line in f:
            knowledge_base.append(json.loads(line))

    print("Generating AIS dataset...")
    ais_data = generate_ais_dataset(knowledge_base, 3500)

    print("Improving CSV dataset...")
    improved_csv = improve_csv_data(csv_data, 1500)

    final_dataset = ais_data + improved_csv

    random.shuffle(final_dataset)

    print(f"Final dataset size: {len(final_dataset)}")

    # Save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(final_dataset, f, indent=2)

    print(f"Saved to {OUTPUT_PATH}")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    build_dataset(
        csv_path="gpt_format_Dataset.csv",
        knowledge_path="knowledge_base.jsonl"
    )