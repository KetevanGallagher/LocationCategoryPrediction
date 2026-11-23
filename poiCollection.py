import time
from pyrosm import OSM
import numpy as np

np.float = float


# bbox as [west, south, east, north] 
#split into smaller areas to process and get regions 
originalBbox = [-80.161139, 43.286294, -78.436960, 44.516575] 
bboxes = [] 
for i in range(20): 
    for j in range(20): 
        west = -80.161139 + i* (80.161139 - 78.436960)*(1/20)  
        east = -80.161139 + (i+1)* (80.161139 - 78.436960)*(1/20) 
        north = 44.516575 - j* (44.516575 - 43.286294)*(1/20)  
        south = 44.516575 - (j+1)* (44.516575 - 43.286294)*(1/20)  
        newSlice = [west, south, east, north] 
        bboxes.append(newSlice)

n = 20

# get the region of each lat lon to use later
MIN_LON, MIN_LAT, MAX_LON, MAX_LAT = originalBbox

def region(lat, lon):
    i = min(max(int((lon - MIN_LON) / (MAX_LON - MIN_LON) * n), 0), n - 1)
    j = min(max(int((MAX_LAT - lat) / (MAX_LAT - MIN_LAT) * n), 0), n - 1)
    return i * n + j

#amenity, Sustenance
bar = ["bar", "biergarten", "pub"]
restaurant = ["fast_food", "food_court", "ice_cream", "restaurant"]
cafe = ["cafe"]

#amenity, Education
school = ["first_aid_school", "kindergarten", "language_school", "school"]
higher_ed = ["college", "research_institute", "university"]
art_school = ["dancing_school", "music_school"]
library = ["library"]

#amenity, transport
transport_rental = ["bicycle_rental", "car_rental", "car_sharing"]

#amenity, Financial
bank = ["bank", "payment_centre"]

#amenity, healthcare
health_office = ["clinic", "dentist", "doctors", "hospital", "pharmacy", "social_facility", "veterinary"]

#amenity, Entertainment, Arts & Culture
arts = ["arts_centre"]
performance = ["cinema", "stage", "theatre"]
music = ["music_venue"]
event_centre = ["community_centre", "conference_centre", "events_venue", "exhibition_centre", "nightclub", "social_centre"]
casino = ["casino", "gambling"]

#amenity, Public Service
fire_station = ["fire_station"]
police = ["police"]
post_office = ["post_depot", "post_office"]

#amenity, Others
animal_services = ["animal_shelter", "animal_training"]
shopping = ["marketplace"]
place_of_worship = ["place_of_worship"]

#Building, Accommodation
hotel = ["hotel"]

#Building, Commercial
grocery = ["supermarket"]

#Building, Religious
place_of_worship.extend(["cathedral", "chapel", "church", "monastery", "mosque", "presbytery", "shrine", "synagogue", "temple"])

#Building, Civic/amenity
museum = ["museum"]
transport = ["train_station"]

#Building, sports
sports = ["riding_hall", "sports_hall", "sports_centre", "stadium"]

#Leisure
game_spaces = ["adult_gaming_centre", "amusement_arcade", "bowling_alley", "escape_game"]
arts.extend(["dance"])
sports.extend(["fitness_centre", "fitness_station", "golf_course", "horse_riding", "ice_rink", "miniature_golf"])
park = ["dog_park", "disc_golf_course", "park", "playground", "trampoline_park"]
swimming = ["swimming_area", "swimming_pool", "water_park"]

#Shop, Food, beverages
grocery.extend(["alcohol", "bakery", "beverages", "butcher", "cheese", "chocolate", "coffee", "confectionery", "convenience", "dairy",
                "deli", "farm", "food", "frozen_food", "greengrocer", "health_food", "nuts", "pasta", "pastry", "seafood",
                "spices", "tea", "tortilla", "wine"])

#Shop, General store, department store, mall
shopping.extend(["department_store", "general", "mall", "wholesale"])

#shop, Health and beauty
beauty_centre = ["beauty", "cosmetics", "hairdresser", "massage", "optician", "perfumery", "piercing", "tattoo"]

#shop, Do-it-yourself, household, building materials, gardening
florist = ["florist", "garden_centre"]


categories = {
    "bar": bar, "restaurant": restaurant, "cafe": cafe,
    "school": school, "higher_ed": higher_ed, "art_school": art_school, "library": library,
    "transport_rental": transport_rental, "bank": bank, "health_office": health_office,
    "arts": arts, "performance": performance, "music": music,
    "event_centre": event_centre, "casino": casino,
    "fire_station": fire_station, "police": police, "post_office": post_office,
    "animal_services": animal_services, "shopping": shopping, "place_of_worship": place_of_worship,
    "hotel": hotel, "grocery": grocery, "museum": museum, "transport": transport,
    "sports": sports, "game_spaces": game_spaces, "park": park, "swimming": swimming,
    "beauty_centre": beauty_centre, "florist": florist,
}

#look up category based on tag
valueToCategory = {}
for category, values in categories.items():
    for v in values:
        valueToCategory[v] = category

# osm keys to check
keys = ["amenity", "shop", "leisure", "building"]

#only get the amenities, shops, leisure, and buildings that have the subcategories we're looking for
tags = {key: list(valueToCategory.keys()) for key in keys}

def categorize(row):
    for key in keys:
        val = row.get(key)
        if not val or val != val:
            continue
        for v in val.split(";"):
            v = v.strip()
            category = valueToCategory.get(v)
            if category:
                return category
    return -1

allIDs = set()
count = 0
pois = {}

# for i, bbox in enumerate(bboxes):
#     print("bbox", i + 1, "of", len(bboxes))

allOsm = OSM("gta.osm.pbf", bounding_box=originalBbox)

print("got file")

osmPois = allOsm.get_data_by_custom_criteria(custom_filter=tags, osm_keys_to_keep=keys, extra_attributes=keys)

print("processed file")

# if osmPois is None: 
#     continue


for index, poi in osmPois.iterrows():
    if index not in allIDs:
        category = categorize(poi)
        allIDs.add(index)
        if category != -1:
            if count%100 == 0:
                print(count)
            point = poi.geometry.representative_point()
            lat = point.y
            long = point.x
            r = region(lat, long)
            pois[count] = [r, (lat, long), category]
            count+=1


file = "pois.csv"
f = open(file, "a")
for id in pois:
    val = pois[id]
    toWrite = str(id) + ","
    toWrite += str(val[0]) + ","
    toWrite += str(val[1][0]) + ","
    toWrite += str(val[1][1]) + ","
    toWrite += val[2] + "\n"
    f.write(toWrite)
f.close()
