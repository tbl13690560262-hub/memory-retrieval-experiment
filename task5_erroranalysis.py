import csv
import json
with open("dataset.json", "r", encoding="utf-8") as f:
    dataset=json.load(f)

memories = dataset["memories"]
dev_queries = dataset["dev_queries"]
test_queries = dataset["test_queries"]

with open("predictions.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    predictions = list(reader)

print(len(predictions))
print(predictions[0])
hit1_errors = []

for item in predictions:
    if item["top1_id"] != item["correct_memory_id"]:
        hit1_errors.append(item)
recall3_errors = []

for item in predictions:
    predicted_ids = [
        item["top1_id"],
        item["top2_id"],
        item["top3_id"]
    ]

    if item["correct_memory_id"] not in predicted_ids:
        recall3_errors.append(item)
error_cases = []
def analyze_overlap(query, memory):
    query_words = set(query.lower().split())
    memory_words = set(memory.lower().split())

    common_words = query_words & memory_words
    all_words = query_words | memory_words

    if len(all_words) == 0:
        score = 0
    else:
        score = len(common_words) / len(all_words)

    return common_words, score

for error in recall3_errors:
    query_id = error["query_id"]
    split = error["split"]
    correct_id = error["correct_memory_id"]

    wrong_ids = [
        error["top1_id"],
        error["top2_id"],
        error["top3_id"]
    ]

    correct_text = memories[correct_id]

    wrong_texts = []
    for memory_id in wrong_ids:
        wrong_texts.append(memories[memory_id])

    index = int(query_id[len(split):]) - 1

    if split == "dev":
        query_text = dev_queries[index]["query"]
    else:
        query_text = test_queries[index]["query"]

    error_cases.append({
        "query_id": query_id,
        "method": error["method"],
        "query": query_text,
        "correct_memory": correct_text,
        "wrong_memories": wrong_texts
    })
    common_words, score = analyze_overlap(query_text, correct_text)

    print("Correct memory:", correct_id)
    print("Common words:", common_words)
    print("Keyword score:", score)

    for rank in range(1, 4):
        memory_id = error[f"top{rank}_id"]

        common_words, score = analyze_overlap(
            query_text, memories[memory_id]
        )

        print("Retrieved memory:", memory_id)
        print("Common words:", common_words)
        print("Keyword score:", score)
    for item in predictions:
        if item["query_id"] == error["query_id"] and item["method"] == "semantic":
            print("Query:", query_text)

            for rank in range(1, 4):
                memory_id = item[f"top{rank}_id"]
                score = item[f"top{rank}_score"]

                print("Memory:", memory_id, memories[memory_id])
                print("Semantic score:", score)

for item in predictions:
    if (item["method"] == "keyword"
            and item["split"] == "dev"
            and item["top1_id"] == item["correct_memory_id"]):

        query_id = item["query_id"]
        split = item["split"]
        index = int(query_id[len(split):]) - 1

        query_text = dev_queries[index]["query"]
        correct_id = item["correct_memory_id"]
        correct_text = memories[correct_id]

        common_words, score = analyze_overlap(
            query_text, correct_text
        )

        print("Query ID:", query_id)
        print("Query:", query_text)
        print("Correct memory:", correct_text)
        print("Common words:", common_words)
        print("Keyword score:", score)

        break