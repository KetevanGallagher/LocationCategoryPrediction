
pois = {}

file = "pois.csv"
for line in open(file, "r"):
    line = line.strip()
    line = line.split(",")
    pois[line[0]] = [line[1], (line[2], line[3]), line[4]]


allCategories = {}
maxNum = 0
maxCat = []
regionCount = {}

for id in pois:
    poi = pois[id]
    cat = poi[2]
    if cat not in allCategories:
        allCategories[cat] = 1
    else:
        allCategories[cat] += 1
        if (allCategories[cat] > maxNum):
            maxCat.clear()
            maxCat.append(cat)
            maxNum = allCategories[cat]
        elif (allCategories[cat] == maxNum):
            maxCat.append(cat)

    reg = poi[0]
    if reg not in regionCount:
        regionCount[reg] = 1
    else:
        regionCount[reg] += 1


print(maxNum)
print(maxCat)

print("Num pois:")
print(len(pois))

print("categories:")
[print(cat) for cat in allCategories]

print([str(k) +": "+ str(v) for k, v in regionCount.items()])

print([i for i in range(0, 400) if str(i) not in regionCount])