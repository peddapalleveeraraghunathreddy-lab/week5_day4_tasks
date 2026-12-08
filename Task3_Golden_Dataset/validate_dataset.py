import json

records = []
with open("golden_30.jsonl", "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        item = json.loads(line)
        required = {"question", "ground_truth", "source", "page"}
        if set(item) != required:
            raise ValueError(f"Invalid fields on line {line_number}")
        records.append(item)

pdf_count = sum(r["source"].endswith(".pdf") for r in records)
csv_count = sum(r["source"].endswith(".csv") for r in records)
sql_count = sum(r["source"].startswith("company_database.sql") for r in records)
unknown_count = sum(r["ground_truth"] == "I don't know" for r in records)

print("Total records:", len(records))
print("PDF questions:", pdf_count)
print("CSV questions:", csv_count)
print("SQL questions:", sql_count)
print("Unanswerable questions:", unknown_count)

assert len(records) == 30
assert (pdf_count, csv_count, sql_count) == (15, 8, 7)
assert unknown_count == 5
print("Golden dataset validation passed!")
