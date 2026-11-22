import statistics

ks = [5, 10, 25, 30]
split = "test"

incorrect = [0, 0, 0, 0]
correct = [0, 0, 0, 0]

for num, k in enumerate(ks):
    print("starting " + split + " " + str(k))
    file = split + str(k) + "neighbors.csv"

    for line in open(file, "r"):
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

        if mode == actual:
            correct[num] += 1
        else:
            incorrect[num] += 1

print(split)
print("incorrect", incorrect)
print("correct", correct)
print("accuracy", [c / (c + i) for c, i in zip(correct, incorrect)])
