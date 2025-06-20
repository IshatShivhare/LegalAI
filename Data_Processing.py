import os
import json
import re
import uuid
import fitz  # PyMuPDF
from typing import List, Dict
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
from chromadb import Client
from chromadb.config import Settings

# === Config ===
OPENROUTER_API_KEY = "<OPENROUTER_API_KEY>"
YOUR_SITE_URL = "<YOUR_SITE_URL>"
YOUR_SITE_NAME = "<YOUR_SITE_NAME>"

# === Embedding Setup ===
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# === OpenRouter Setup ===
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

HEADERS = {
    "HTTP-Referer": YOUR_SITE_URL,
    "X-Title": YOUR_SITE_NAME
}

# === Utility Functions ===

def save_jsonl(data: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            json.dump(item, f, ensure_ascii=False)
            f.write('\n')

def filter_similar_questions(qna_list: List[Dict], threshold: float = 0.9) -> List[Dict]:
    filtered = []
    seen_embeddings = []

    for qna in qna_list:
        emb = embedder.encode(qna['input'], convert_to_tensor=True)
        if all(util.cos_sim(emb, prev)[0][0] < threshold for prev in seen_embeddings):
            filtered.append(qna)
            seen_embeddings.append(emb)
    return filtered

def split_into_sections(full_text: str, act_name: str) -> List[Dict]:
    chapter_pattern = r"(CHAPTER\s+[IVXLCDM]+\b[^\n]*)"
    section_pattern = r"(\d+\.\s[^\n]*)"

    splits = re.split(chapter_pattern, full_text)
    structured = []

    if splits:
        preface = splits[0].strip()
        if preface:
            structured.append({
                "act": act_name,
                "chapter": "Introduction",
                "section_id": "",
                "title": "Preface",
                "text": preface
            })

        for i in range(1, len(splits), 2):
            chapter_heading = splits[i].strip()
            chapter_body = splits[i + 1].strip() if i + 1 < len(splits) else ""

            section_parts = re.split(section_pattern, chapter_body)
            for j in range(1, len(section_parts), 2):
                section_id = section_parts[j].strip().split('.')[0]
                title_line = section_parts[j].strip()
                section_text = section_parts[j + 1].strip() if j + 1 < len(section_parts) else ""

                structured.append({
                    "act": act_name,
                    "chapter": chapter_heading,
                    "section_id": section_id,
                    "title": title_line,
                    "text": section_text
                })

    return structured

# === Chroma Setup ===
chroma_client = Client(Settings(anonymized_telemetry=False))
collection_name = "law_sections"

if chroma_client.get_or_create_collection(name=collection_name):
    collection = chroma_client.get_collection(collection_name)
else:
    collection = chroma_client.create_collection(collection_name)

def store_sections_in_vector_db(sections: List[Dict]):
    for section in sections:
        doc_id = f"{section['section_id']}_{uuid.uuid4().hex[:6]}"
        metadata = {
            "section_id": section["section_id"],
            "title": section.get("title", ""),
        }
        collection.add(
            documents=[section["text"]],
            metadatas=[metadata],
            ids=[doc_id]
        )

# === Extractor Agent ===
def extractor_agent(law_path: str, law_name: str) -> List[Dict]:
    with fitz.open(law_path) as doc:
        full_text = "\n".join(page.get_text() for page in doc)

    structured_sections = split_into_sections(full_text, law_name)
    final_output = []

    for idx, sec in enumerate(structured_sections):
        prompt = (
            "You are an AI legal document processor. Structure this legal section.\n"
            "Output format: [{\"act\": \"...\", \"chapter\": \"...\", \"section_id\": \"...\", \"title\": \"...\", \"text\": \"...\"}]\n\n"
            f"Act: {sec['act']}\nChapter: {sec['chapter']}\nTitle: {sec['title']}\nText:\n{sec['text'][:4000]}"
        )
        try:
            response = client.chat.completions.create(
                extra_headers=HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}]
            )
            structured = json.loads(response.choices[0].message.content)
            final_output.extend(structured)
        except Exception as e:
            print(f"⚠️ Error processing section {idx + 1}: {e}")

    return final_output

# === QnA Generator Agent ===
def qna_generator_agent(section: Dict) -> List[Dict]:
    prompt = (
        f"You are a legal chatbot trainer. Based on the following section from the Act: '{section['act']}', "
        f"Chapter: '{section['chapter']}', generate 3–5 diverse real-world legal questions and provide accurate answers.\n\n"
        f"Format: [{{\"question\": \"...\", \"answer\": \"...\"}}, ...]\n\n"
        f"Section {section['section_id']}: {section['title']}\n\n"
        f"{section['text'][:4000]}"
    )

    response = client.chat.completions.create(
        extra_headers=HEADERS,
        model="mistralai/mistral-7b-instruct:free",
        messages=[{"role": "user", "content": prompt}]
    )

    raw_qnas = json.loads(response.choices[0].message.content)
    sft_qnas = []
    for item in raw_qnas:
        sft_qnas.append({
            "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text']}\n\nQuestion:\n{item['question']}",
            "output": item["answer"]
        })
    return sft_qnas

# === Verifier Agent ===
def verifier_agent(qna_list: List[Dict], section: Dict) -> List[Dict]:
    sft_pairs = []

    for qna in qna_list:
        question = qna["input"].split("Question:\n")[-1]
        answer = qna["output"]

        prompt = (
            f"Verify the legal accuracy of this Q&A based on the section from Act: '{section['act']}', Chapter: '{section['chapter']}'.\n"
            f"If the answer is invalid, correct it and briefly explain why.\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            f"Context:\n{section['text'][:4000]}"
        )

        try:
            response = client.chat.completions.create(
                extra_headers=HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}]
            )
            result = json.loads(response.choices[0].message.content)

            validated_answer = result.get("validated_answer", answer if result.get("is_valid", True) else "")

            sft_pairs.append({
                "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text']}\n\nQuestion:\n{question}",
                "output": validated_answer
            })
        except Exception as e:
            print(f"⚠️ Verifier failed for question: {question}\nError: {e}")

    return sft_pairs

# === Paraphrase Agent ===
def paraphrase_and_filter_agent(validated_qnas: List[Dict], section: Dict) -> List[Dict]:
    sft_pairs = []

    for qna in validated_qnas:
        original_question = qna["input"].split("Question:\n")[-1]
        answer = qna["output"]

        prompt = (
            f"Generate 2–3 paraphrased versions of this legal question without changing its meaning. "
            f"Do not change the answer.\n\n"
            f"Question: {original_question}"
        )

        try:
            response = client.chat.completions.create(
                extra_headers=HEADERS,
                model="mistralai/mistral-7b-instruct:free",
                messages=[{"role": "user", "content": prompt}]
            )
            paraphrases = json.loads(response.choices[0].message.content)

            for para_q in paraphrases:
                sft_pairs.append({
                    "input": f"Act: {section['act']}\nChapter: {section['chapter']}\nContext:\n{section['text']}\n\nQuestion:\n{para_q}",
                    "output": answer
                })

        except Exception as e:
            print(f"⚠️ Paraphraser failed for Q: {original_question}\nError: {e}")

    return filter_similar_questions(sft_pairs)

# === Main Pipeline ===
def run_pipeline(laws: List[str]):
    for law_path in laws:
        law_name = os.path.splitext(os.path.basename(law_path))[0]
        print(f"\n📘 Processing law: {law_name}")

        structured_sections = extractor_agent(law_path, law_name)
        store_sections_in_vector_db(structured_sections)

        all_qnas = []

        for section in structured_sections:
            qna_list = qna_generator_agent(section)
            verified_qnas = verifier_agent(qna_list, section)
            final_qnas = paraphrase_and_filter_agent(verified_qnas, section)
            all_qnas.extend(final_qnas)

        output_path = f"./dataset/{law_name}_qna_final.jsonl"
        save_jsonl(all_qnas, output_path)
        print(f"✅ Saved {len(all_qnas)} entries to {output_path}")
