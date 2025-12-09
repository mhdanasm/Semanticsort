import os
import re
import shutil
import pdfplumber
import numpy as np
from sentence_transformers import SentenceTransformer, util

# --- CONFIGURATION (Relative Paths) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_FOLDER = os.path.join(BASE_DIR, "data", "inputs")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "outputs")
PROCESSED_FOLDER = os.path.join(BASE_DIR, "data", "processed")

CATEGORIES = [
    "Probability", "Linear Algebra", "Signal Processing", 
    "Detection Estimation", "OFDM", "MIMO", 
    "Wireless Communication", "Information Theory",       
    "Aptitude and Puzzles", "Coding"
]

START_PATTERN = r'^(Q?\d+[\.\)])'

# --- SETUP ---
print("🧠 Loading AI Model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
category_embeddings = model.encode(CATEGORIES, convert_to_tensor=True)

def append_to_text_file(category, new_questions):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    file_path = os.path.join(OUTPUT_FOLDER, f"{category}.txt")
    
    with open(file_path, "a", encoding="utf-8") as f:
        for q in new_questions:
            f.write(q + "\n" + "-"*80 + "\n")
            
    print(f"   -> Saved {len(new_questions)} Qs to {category}.txt")

def parse_and_process(pdf_path):
    print(f"📄 Processing {os.path.basename(pdf_path)}...")
    batch_questions = {cat: [] for cat in CATEGORIES}
    batch_questions["Uncategorized"] = []
    current_buffer = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.split('\n'):
                line = line.strip()
                if not line: continue

                if re.match(START_PATTERN, line):
                    if current_buffer:
                        full_text = "\n".join(current_buffer)
                        if len(full_text) > 15:
                            # AI Semantic Search
                            q_emb = model.encode(full_text, convert_to_tensor=True)
                            scores = util.cos_sim(q_emb, category_embeddings)
                            best_idx = np.argmax(scores.cpu().numpy())
                            
                            if scores[0][best_idx] > 0.25:
                                batch_questions[CATEGORIES[best_idx]].append(full_text)
                            else:
                                batch_questions["Uncategorized"].append(full_text)
                    current_buffer = [line]
                else:
                    current_buffer.append(line)

    # Flush final buffer
    if current_buffer:
        full_text = "\n".join(current_buffer)
        if len(full_text) > 15:
            q_emb = model.encode(full_text, convert_to_tensor=True)
            scores = util.cos_sim(q_emb, category_embeddings)
            best_idx = np.argmax(scores.cpu().numpy())
            batch_questions[CATEGORIES[best_idx]].append(full_text)

    # Save
    for cat, qs in batch_questions.items():
        if qs: append_to_text_file(cat, qs)

if __name__ == "__main__":
    os.makedirs(SOURCE_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)

    all_files = [f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith('.pdf')]
    
    if not all_files:
        print(f"⚠️ No PDFs found in {SOURCE_FOLDER}. Please add some files!")
    else:
        print(f"🚀 Found {len(all_files)} PDFs. Starting batch process...")
        for filename in all_files:
            full_path = os.path.join(SOURCE_FOLDER, filename)
            try:
                parse_and_process(full_path)
                shutil.move(full_path, os.path.join(PROCESSED_FOLDER, filename))
                print(f"✅ Finished & Moved: {filename}\n")
            except Exception as e:
                print(f"❌ Error: {e}\n")