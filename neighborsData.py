from haversine import haversine

ks = [5, 10, 25, 30]

files = ["train.csv", "test.csv", "validation.csv"]

west, south, east, north = [-80.161139, 43.286294, -78.436960, 44.516575]
cellWidth = haversine((north, west), (north, east)) / 20
cellHeight = haversine((south, west), (north, west)) / 20
minCell = 0.99 * min(cellWidth, cellHeight)

pois = {}
categories = set()

for file in files:
    pois[file] = {}

    for line in open(file, "r"):
        line = line.strip().split(",")

        id = line[0]
        category = line[4]

        pois[file][id] = [int(line[1]), (float(line[2]), float(line[3])), category]

        categories.add(category)


categoryToInt = {category: i for i, category in enumerate(sorted(categories))}

f = open("categoryMapping.csv", "w")

for category in categoryToInt:
    f.write(str(categoryToInt[category]) + "," + category + "\n")

f.close()


regionCounts = {}

for file in files:
    regionCounts[file] = {}

    for id in pois[file]:
        reg = pois[file][id][0]

        if reg not in regionCounts[file]:
            regionCounts[file][reg] = set()

        regionCounts[file][reg].add(id)


def kNearest(k, id, curPois, curRegions):
    poi = curPois[id]
    reg = poi[0]
    coords = poi[1]
    col = reg // 20
    row = reg % 20

    closest = []

    ring = 0
    while ring < 20:
        for c in range(col - ring, col + ring + 1):
            for r in range(row - ring, row + ring + 1):
                if max(abs(c - col), abs(r - row)) != ring:
                    continue
                if not (0 <= c < 20 and 0 <= r < 20):
                    continue

                newReg = c * 20 + r
                if newReg not in curRegions:
                    continue

                for p in curRegions[newReg]:
                    if p != id:
                        dist = haversine(curPois[p][1], coords)

                        if len(closest) < k:
                            closest.append((dist, p))
                            closest.sort()
                        elif dist < closest[-1][0]:
                            closest[-1] = (dist, p)
                            closest.sort()

        if len(closest) == k and closest[-1][0] <= ring * minCell:
            break

        ring += 1

    
    return closest


for file in files:
    print(file)
    curPOIs = pois[file]

    for k in ks:
        print("k: " + str(k))
        outputFile = file.replace(".csv", str(k) + "neighborsDist.csv")

        f = open(outputFile, "w")

        for c, id in enumerate(curPOIs):
            if (c % 1000 == 0):
                print(str(100*c/len(curPOIs)) + " percent done")
            poi = curPOIs[id]

            closest = kNearest(k, id, curPOIs, regionCounts[file])

            toWrite = str(id) + ","
            toWrite += str(categoryToInt[poi[2]])

            for dist, neighbor in closest:
                toWrite += "," + str(dist) + "," + str(categoryToInt[curPOIs[neighbor][2]])

            toWrite += "\n"

            f.write(toWrite)

        f.close()

        print("Finished:", outputFile)