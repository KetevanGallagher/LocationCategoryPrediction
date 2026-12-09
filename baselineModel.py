import statistics
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

ks = [5, 10, 25, 30]
split = "test"

incorrect = [0, 0, 0, 0]
correct = [0, 0, 0, 0]

actuals = [[] for i in ks]
preds = [[] for i in ks]

#category mapping
categoryNames = {}

with open("categoryMapping.csv", "r") as f:
    for line in f:
        category_id, category = line.strip().split(",", 1)
        categoryNames[int(category_id)] = category


for num, k in enumerate(ks):
    print("starting " + split + " " + str(k))
    file = split + str(k) + "neighbors.csv"

    with open(file, "r") as f:
        for line in f:
            line = line.strip().split(",")
            actual = int(line[1])
            neighbors = [int(c) for c in line[2:]]

            modes = statistics.multimode(neighbors)
            mode = modes[0]

            if len(modes) != 1:
                for neighborCat in neighbors:
                    if neighborCat in modes:
                        mode = neighborCat
                        break

            actuals[num].append(actual)
            preds[num].append(mode)

            if mode == actual:
                correct[num] += 1
            else:
                incorrect[num] += 1


print(split)
print("incorrect:", incorrect)
print("correct:", correct)

# Top-1 accuracy
top1 = [
    accuracy_score(actual, predictions)
    for actual, predictions in zip(actuals, preds)
]

# Macro F1
macro_f1 = [
    f1_score(
        actual,
        predictions,
        labels=sorted(set(actual)),
        average="macro",
        zero_division=0
    )
    for actual, predictions in zip(actuals, preds)
]

print("Top-1 Accuracy:", top1)
print("Macro F1:", macro_f1)


#for each category
for num, k in enumerate(ks):
    print("Results for k =", k)

    labels = sorted(set(actuals[num]))
    names = [categoryNames[i] for i in labels]

    print(classification_report(actuals[num], preds[num], labels=labels, target_names=names, zero_division=0))

    report = classification_report(actuals[num], preds[num], labels=labels,target_names=names, output_dict=True, zero_division=0)

    failed = [name for name in names if report[name]["recall"] == 0]

    print("Categories with no recall:", failed)

    badRecall = [(name, report[name]["recall"]) for name in names if report[name]["recall"] < 0.2]

    print("Categories with recall below 20%:", badRecall)

    top10 = sorted([(name, report[name]["recall"]) for name in names], key=lambda x: x[1], reverse=True)[:10]

    print("\nTop 10 categories by recall:")
    print(", ".join("{} ({:.1f}%)".format(name, recall * 100) for name, recall in top10))