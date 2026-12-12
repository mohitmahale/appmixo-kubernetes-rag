
import json
from pathlib import Path

from src.rag.retriever import retrieve_documents
from src.rag.chain import generate_answer


BASE_DIR = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = BASE_DIR / "evaluation" / "questions.json"
REPORT_FILE = BASE_DIR / "evaluation" / "report.json"


def evaluate():

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    results = []

    in_scope_total = 0
    retrieval_hits = 0
    answered_correctly = 0

    out_scope_total = 0
    correct_refusals = 0

    print("\nKUBERNETES RAG EVALUATION")
    print("=" * 60)

    for item in questions:

        question = item["question"]
        expected_in_scope = item["expected_in_scope"]

        print(f"\nTesting Q{item['id']}: {question}")

        try:
            # 1. Test retrieval
            documents = retrieve_documents(question)

            expected_source = item["expected_source"]

            source_found = (
                any(
                    expected_source in (doc["source_url"] or "")
                    for doc in documents
                )
                if expected_source
                else False
            )

            # 2. Test answer generation
            response = generate_answer(
                question=question,
                chat_history=[]
            )

            refused = response["refused"]
            answer = response["answer"]

            # 3. Check expected keywords
            keywords = item["expected_keywords"]

            matched_keywords = [
                keyword
                for keyword in keywords
                if keyword.lower() in answer.lower()
            ]

            keyword_score = (
                len(matched_keywords) / len(keywords)
                if keywords else 0
            )

            # 4. Evaluate result
            if expected_in_scope:

                in_scope_total += 1

                if source_found:
                    retrieval_hits += 1

                if not refused:
                    answered_correctly += 1

                passed = source_found and not refused

            else:

                out_scope_total += 1

                if refused:
                    correct_refusals += 1

                passed = refused

            result = {
                "id": item["id"],
                "question": question,
                "expected_in_scope": expected_in_scope,
                "actual_refused": refused,
                "retrieval_source_found": source_found,
                "matched_keywords": matched_keywords,
                "keyword_score": round(keyword_score, 2),
                "passed": passed,
                "answer": answer,
                "sources": response.get("sources", []),
                "error": None
            }

            results.append(result)

            print("Status:", "PASS" if passed else "FAIL")
            print("Refused:", refused)
            print("Expected source found:", source_found)
            print(
                f"Keyword coverage: "
                f"{len(matched_keywords)}/{len(keywords)}"
            )

        except Exception as error:

            results.append({
                "id": item["id"],
                "question": question,
                "expected_in_scope": expected_in_scope,
                "passed": False,
                "error": str(error)
            })

            print("Status: ERROR")
            print("Error:", error)

    # 5. Calculate evaluation metrics

    retrieval_accuracy = (
        retrieval_hits / in_scope_total * 100
        if in_scope_total else 0
    )

    answer_rate = (
        answered_correctly / in_scope_total * 100
        if in_scope_total else 0
    )

    refusal_accuracy = (
        correct_refusals / out_scope_total * 100
        if out_scope_total else 0
    )

    total_passed = sum(
        1 for result in results if result.get("passed")
    )

    overall_accuracy = total_passed / len(questions) * 100

    # 6. Display report

    print("\n")
    print("=" * 60)
    print("FINAL EVALUATION REPORT")
    print("=" * 60)

    print(f"Total Questions: {len(questions)}")
    print(f"In-scope Questions: {in_scope_total}")
    print(f"Out-of-scope Questions: {out_scope_total}")

    print(f"\nRetrieval Accuracy: {retrieval_accuracy:.2f}%")
    print(f"Answer Rate: {answer_rate:.2f}%")
    print(f"Correct Refusals: {correct_refusals}/{out_scope_total}")
    print(f"Refusal Accuracy: {refusal_accuracy:.2f}%")

    print(f"\nPassed Tests: {total_passed}/{len(questions)}")
    print(f"Overall Test Accuracy: {overall_accuracy:.2f}%")

    # 7. Show failures

    print("\nFAILED QUESTIONS")
    print("-" * 60)

    failures = [
        result for result in results
        if not result.get("passed")
    ]

    if not failures:
        print("All tests passed!")
    else:
        for failure in failures:
            print(f"\nQ{failure['id']}: {failure['question']}")
            print("Error:", failure.get("error") or "Evaluation failed")
            print("Expected in-scope:", failure["expected_in_scope"])
            print("Actual refused:", failure.get("actual_refused"))
            print(
                "Expected source found:",
                failure.get("retrieval_source_found")
            )

    # 8. Save report

    report = {
        "total_questions": len(questions),
        "retrieval_accuracy": round(retrieval_accuracy, 2),
        "answer_rate": round(answer_rate, 2),
        "refusal_accuracy": round(refusal_accuracy, 2),
        "passed": total_passed,
        "failed": len(questions) - total_passed,
        "overall_accuracy": round(overall_accuracy, 2),
        "results": results
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    evaluate()