\# 🧠 AI-Powered Interview Question Sorter



> A "Vibe Coded" project that uses Semantic Search (BERT) to automatically organize unstructured PDF interview dumps into clean, categorized study guides.



\## 🚀 The Problem

I had 30+ PDFs containing thousands of mixed interview questions (MIMO, Linear Algebra, Coding). Sorting them manually was impossible. Keyword matching failed because "Eigenvalue" belongs to "Linear Algebra" even if the file doesn't say "Algebra".



\## 🛠️ The Solution

I built a Python automation pipeline that:

1\. \*\*Parses\*\* unstructured PDFs using a State Machine logic (Buffer Reading).

2\. \*\*Embeds\*\* text into vector space using `sentence-transformers` (Hugging Face).

3\. \*\*Classifies\*\* questions semantically (Zero-Shot Classification) against topics like \*Signal Processing\*, \*Information Theory\*, and \*Aptitude\*.

4\. \*\*Compiles\*\* them into clean `.txt` guides.



\## 📦 Tech Stack

\* \*\*Python 3.x\*\*

\* \*\*Sentence Transformers\*\* (all-MiniLM-L6-v2) for vector embeddings.

\* \*\*PDFPlumber\*\* for text extraction.

\* \*\*Numpy\*\* for cosine similarity calculations.



\## ⚡ How to Run

1\. Clone the repo

2\. Install dependencies:

&nbsp;  ```bash

&nbsp;  pip install -r requirements.txt

