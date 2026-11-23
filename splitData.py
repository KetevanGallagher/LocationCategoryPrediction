import random

pois = {}

file = "pois.csv"
for line in open(file, "r"):
    line = line.strip()
    line = line.split(",")
    pois[line[0]] = [line[1], (line[2], line[3]), line[4]]

regionCount = {}

for id in pois:
    poi = pois[id]
    cat = poi[2]
    reg = int(poi[0])
    if reg not in regionCount:
        regionCount[reg] = 1
    else:
        regionCount[reg] += 1

for i in range(0, 400):
    if i not in regionCount:
        regionCount[i] = 0


testStart = random.randrange(0, 400)

goal = len(pois)*0.15

def getRegions(excluded):
    #use BFS to get the test and val regions
    testStart = random.choice(list(set(range(400)) - excluded))
    regs = {testStart}
    amt = regionCount[testStart]
    queue = [testStart]

    while amt < goal:
        current = queue.pop(0)
        i = current //20
        j = current % 20

        adjacent = []

        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni = i + di
                nj = j + dj

                if (di != 0 or dj != 0) and 0 <= ni < 20 and 0 <= nj < 20:
                    newReg = ni * 20 + nj
                    if newReg not in regs and newReg not in excluded:
                        adjacent.append(newReg)


        for newReg in adjacent:
            if newReg not in regs:
                regs.add(newReg)
                amt += regionCount[newReg]
                queue.append(newReg)

                if amt >= goal:
                    break

    return regs

testRegions = getRegions(set())
print("test")
print(testRegions)
print(sum([regionCount[i] for i in testRegions]))
print("val")
valRegions = getRegions({i for i in testRegions})
print(valRegions)
print(sum([regionCount[i] for i in valRegions]))

file = "train.csv"
ftr = open(file, "a")
file = "test.csv"
fte = open(file, "a")
file = "validation.csv"
fval = open(file, "a")


for id in pois:
    poi = pois[id]
    reg = int(poi[0])
    toWrite = str(id) + ","
    toWrite += str(poi[0]) + ","
    toWrite += str(poi[1][0]) + ","
    toWrite += str(poi[1][1]) + ","
    toWrite += poi[2] + "\n"
    if reg in valRegions:
        fval.write(toWrite)
    elif reg in testRegions:
        fte.write(toWrite)
    else:
        ftr.write(toWrite)

ftr.close()
fte.close()
fval.close()