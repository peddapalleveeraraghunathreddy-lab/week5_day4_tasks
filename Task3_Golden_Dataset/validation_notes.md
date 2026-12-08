# Golden Dataset Validation Notes

## Dataset composition
- 30 question/ground-truth pairs.
- 15 questions from PDF policy documents.
- 8 questions from Employee_Records.csv.
- 7 questions from company_database.sql.
- 5 unanswerable questions use the exact expected answer: `I don't know`.

## Validation procedure
1. Parse every JSONL line as an independent JSON object.
2. Confirm each record contains question, ground_truth, source, and page.
3. Verify the 15/8/7 source distribution and exactly five unanswerable answers.
4. Compare PDF answers with the named PDF and page.
5. Compare CSV answers with the named CSV rows and fields.
6. Compare SQL answers with the table definitions and INSERT statements.
7. Have a peer review questions Q01–Q10 for clarity and source correctness.

## Peer review status
Peer review is pending until an actual peer reviews 10 questions. Record the reviewer's name, date, comments, and corrections in peer_review_template.md.
