
from hybrid_search import HybridSearch
from reranker import CrossEncoderReranker
import time


# Evaluation dataset
questions = [
    ("What is the yearly paid vacation allowance?", "D41"),
    ("How many days off can staff take when they are ill?", "D42"),
    ("How frequently is remote working permitted?", "D43"),
    ("On which date are monthly wages transferred?", "D44"),
    ("What is the initial employment assessment duration?", "D45"),
    ("During what hours does the office normally operate?", "D46"),
    ("How much maternity leave can eligible employees receive?", "D47"),
    ("At what age do employees normally retire?", "D48"),
    ("How many formal appraisals happen annually?", "D49"),
    ("How long does new-hire orientation last?", "D50")
]


def find_rank(results, correct_id):

    for position, doc in enumerate(results, start=1):

        if doc["id"] == correct_id:
            return position

    return None


def main():

    print("\n" + "=" * 60)
    print("CROSS-ENCODER RERANKER EVALUATION")
    print("=" * 60)

    # Initialize retrieval and reranking
    hybrid = HybridSearch()

    reranker = CrossEncoderReranker()

    before_ranks = []
    after_ranks = []
    latencies = []

    # Evaluate all questions
    for number, (question, correct_id) in enumerate(
        questions, start=1
    ):

        print("\n" + "-" * 60)
        print(f"QUESTION {number}")
        print("-" * 60)

        print("Question:", question)
        print("Expected document:", correct_id)

        # Retrieve top 20
        retrieval_start = time.perf_counter()

        retrieved = hybrid.search(
            question,
            top_k=20
        )

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        ) * 1000

        # Find correct rank before reranking
        before_rank = find_rank(
            retrieved,
            correct_id
        )

        # Rerank all 20 to measure the complete ranking
        reranked_all, rerank_latency = reranker.rerank(
            question,
            retrieved,
            top_k=20
        )

        # Find correct rank after reranking
        after_rank = find_rank(
            reranked_all,
            correct_id
        )

        # Keep top 5 for final retrieval
        final_results = reranked_all[:5]

        # Store metrics
        before_ranks.append(
            before_rank if before_rank is not None else 21
        )

        after_ranks.append(
            after_rank if after_rank is not None else 21
        )

        latencies.append(rerank_latency)

        # Print results
        print("\nBEFORE RERANKING")
        print("Correct chunk rank:", before_rank)

        print("\nAFTER RERANKING")
        print("Correct chunk rank:", after_rank)

        print("\nLATENCY")
        print(
            "Hybrid retrieval:",
            round(retrieval_latency, 2),
            "ms"
        )

        print(
            "Cross-encoder reranking:",
            round(rerank_latency, 2),
            "ms"
        )

        print("\nFINAL TOP 5 DOCUMENTS")

        for position, doc in enumerate(
            final_results, start=1
        ):

            print(
                f"{position}. {doc['id']} | "
                f"Score: {doc['reranker_score']:.4f}"
            )

        if any(
            doc["id"] == correct_id
            for doc in final_results
        ):
            print("Correct document found in top 5!")
        else:
            print("Correct document not found in top 5.")

    # Calculate average metrics
    average_before = sum(before_ranks) / len(before_ranks)

    average_after = sum(after_ranks) / len(after_ranks)

    average_latency = sum(latencies) / len(latencies)

    # Count top 5 successes
    top5_success = sum(
        1 for rank in after_ranks if rank <= 5
    )

    # Final report
    print("\n")
    print("=" * 60)
    print("FINAL EVALUATION RESULTS")
    print("=" * 60)

    print("Total questions:", len(questions))

    print(
        "Average rank before reranking:",
        round(average_before, 2)
    )

    print(
        "Average rank after reranking:",
        round(average_after, 2)
    )

    print(
        "Average extra latency:",
        round(average_latency, 2),
        "ms"
    )

    print(
        "Correct documents in final top 5:",
        top5_success,
        "/",
        len(questions)
    )

    print("\nRANK COMPARISON")

    for index in range(len(questions)):

        print(
            f"Question {index + 1}: "
            f"Before = {before_ranks[index]}, "
            f"After = {after_ranks[index]}"
        )

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
