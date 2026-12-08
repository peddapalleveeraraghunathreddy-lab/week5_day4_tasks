# Task 3 – Golden Dataset

Fictional ABC Technologies dataset for enterprise RAG evaluation.

## Contents
- golden_30.jsonl
- source_pdfs/ (three fictional policy PDFs)
- source_csv/Employee_Records.csv
- source_sql/company_database.sql
- validation_notes.md
- peer_review_template.md
- validate_dataset.py

## Distribution
- 15 PDF questions
- 8 CSV questions
- 7 SQL questions
- 5 unanswerable questions with ground truth `I don't know`

Each JSONL record contains question, ground_truth, source, and page. The page field is a PDF page number or null for CSV/SQL records. All company and employee data is fictional.
