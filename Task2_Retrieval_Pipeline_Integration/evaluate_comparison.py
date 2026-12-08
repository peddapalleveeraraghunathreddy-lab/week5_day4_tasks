
from retrieval_pipeline import RetrievalPipeline


# Five evaluation questions
questions = [
    ("How many paid vacation days are provided annually?", "T2D01"),
    ("What is the yearly medical leave allowance?", "T2D02"),
    ("How many days per week can employees work remotely?", "T2D03"),
    ("When does the company deposit employee salaries?", "T2D04"),
    ("How long must a new employee serve probation?", "T2D05")
]


def evaluate_pipeline(pipeline, question, expected_id):

    results = pipeline.search(question)

    found = any(
        doc["id"] == expected_id
        for doc in results
    )

    print("\nQuestion:", question)
    print("Expected document:", expected_id)
    print("Retrieved documents:")

    for rank, doc in enumerate(results, start=1):

        print(
            f"{rank}. {doc['id']} - {doc['text']}"
        )

    print(
        "Expected document found:",
        "Yes" if found else "No"
    )

    return results, found


def main():

    print("=" * 60)
    print("RETRIEVAL PIPELINE COMPARISON")
    print("=" * 60)

    # Pipeline without reranker
    print("\nINITIALIZING PIPELINE WITHOUT RERANKER")

    pipeline_off = RetrievalPipeline(
        overrides={"use_reranker": False}
    )

    # Pipeline with reranker
    print("\nINITIALIZING PIPELINE WITH RERANKER")

    pipeline_on = RetrievalPipeline(
        overrides={"use_reranker": True}
    )

    comparison = []

    for number, (question, expected_id) in enumerate(
        questions, start=1
    ):

        print("\n" + "#" * 60)
        print("QUESTION", number)
        print("#" * 60)

        print("\n--- RERANKER OFF ---")

        results_off, found_off = evaluate_pipeline(
            pipeline_off,
            question,
            expected_id
        )

        print("\n--- RERANKER ON ---")

        results_on, found_on = evaluate_pipeline(
            pipeline_on,
            question,
            expected_id
        )

        comparison.append({
            "question": question,
            "expected": expected_id,
            "off": found_off,
            "on": found_on
        })

    # Final comparison table
    print("\n")
    print("=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(
        f"{'Question':<12}"
        f"{'Reranker OFF':<18}"
        f"{'Reranker ON':<18}"
    )

    print("-" * 48)

    for index, item in enumerate(comparison, start=1):

        off_result = "Found" if item["off"] else "Not found"
        on_result = "Found" if item["on"] else "Not found"

        print(
            f"{'Q' + str(index):<12}"
            f"{off_result:<18}"
            f"{on_result:<18}"
        )

    off_total = sum(item["off"] for item in comparison)
    on_total = sum(item["on"] for item in comparison)

    print("-" * 48)

    print("Correct results without reranker:", off_total, "/ 5")
    print("Correct results with reranker:", on_total, "/ 5")

    print("\nManual quality review:")
    print("Review the retrieved text for each question.")
    print("Classify each result as Correct, Partly Correct, or Wrong.")

    print("\nComparison completed successfully!")


if __name__ == "__main__":
    main()
