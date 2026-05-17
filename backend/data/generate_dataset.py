import json, random
random.seed(42)

TEMPLATES = [
    ("Farmers in {state} cannot access real-time mandi prices, causing {pct}% crop loss.", ["SDG 2", "SDG 8"], "agriculture", ["price discovery", "agritech", "farmer app"]),
    ("Rural patients in {state} travel {dist} km to reach the nearest specialist.", ["SDG 3", "SDG 10"], "healthcare", ["telemedicine", "health records", "mHealth"]),
    ("Government school students in {state} have no internet access.", ["SDG 4", "SDG 10"], "education", ["offline edtech", "digital literacy", "low-bandwidth learning"]),
    ("Villages in {state} lack piped drinking water, forcing women to walk {dist} km daily.", ["SDG 6", "SDG 5"], "water", ["water supply monitoring", "pipeline tracking"]),
    ("Remote villages in {state} have no electricity, relying on kerosene lamps.", ["SDG 7", "SDG 3"], "energy", ["solar microgrid", "rural electrification"]),
    ("Citizens in {state} face corruption and delays accessing {service} government services.", ["SDG 16", "SDG 10"], "governance", ["e-governance", "grievance redressal"]),
    ("Traffic congestion in {city} wastes {pct}% of daily commute time.", ["SDG 11", "SDG 13"], "urban", ["traffic management", "smart signal"]),
    ("Deforestation in {state} has reduced forest cover by {pct}% in the last decade.", ["SDG 15", "SDG 13"], "environment", ["forest monitoring", "satellite detection"]),
    ("Street vendors in {city} have no access to formal credit.", ["SDG 1", "SDG 8"], "fintech", ["micro-credit scoring", "MSME fintech"]),
    ("Women in {city} feel unsafe using public transport at night.", ["SDG 5", "SDG 11"], "safety", ["women safety app", "safe route mapping"]),
    ("Farmers in {state} cannot identify crop diseases early, losing {pct}% of yield.", ["SDG 2", "SDG 9"], "agriculture", ["crop disease detection", "AI pest control"]),
    ("ASHA workers in {state} lack digital tools to track maternal health.", ["SDG 3", "SDG 5"], "healthcare", ["health records", "community health tracking"]),
    ("First-generation learners in {state} struggle with {subject} due to lack of resources.", ["SDG 4", "SDG 1"], "education", ["adaptive learning", "vernacular education"]),
    ("Groundwater contamination in {state} is causing disease among {pct}% of population.", ["SDG 6", "SDG 3"], "water", ["water quality monitoring", "IoT sensor"]),
    ("Solar panel maintenance in {state} is poor due to lack of monitoring systems.", ["SDG 7", "SDG 9"], "energy", ["solar monitoring", "predictive maintenance"]),
    ("Land record disputes in {state} waste years in court.", ["SDG 16", "SDG 1"], "governance", ["land registry", "blockchain land records"]),
    ("Municipal waste segregation in {city} is below {pct}%, causing landfill overflow.", ["SDG 11", "SDG 12"], "urban", ["waste management", "smart bins"]),
    ("Plastic waste dumping in {state} rivers is unregulated.", ["SDG 14", "SDG 12"], "environment", ["plastic waste tracking", "river pollution monitoring"]),
    ("Migrant workers in {state} cannot send money home without high fees.", ["SDG 10", "SDG 8"], "fintech", ["remittance platform", "migrant worker fintech"]),
    ("Road accident victims in {state} die due to delayed ambulance response.", ["SDG 3", "SDG 11"], "safety", ["ambulance dispatch", "emergency response"]),
    ("Lack of cold storage in {state} causes {pct}% of {crop} to rot before reaching markets.", ["SDG 2", "SDG 9"], "agriculture", ["supply chain", "cold chain logistics"]),
    ("Counterfeit medicines in {state} markets are causing patient harm.", ["SDG 3", "SDG 16"], "healthcare", ["drug authentication", "blockchain pharmacy"]),
    ("School dropout rates in {state} are {pct}% due to poverty.", ["SDG 4", "SDG 5"], "education", ["attendance tracking", "dropout prediction"]),
    ("Farmers in {state} have no real-time data on groundwater levels.", ["SDG 6", "SDG 2"], "water", ["groundwater monitoring", "smart irrigation"]),
    ("Small businesses in {state} face {pct}% power cuts daily.", ["SDG 7", "SDG 8"], "energy", ["energy storage", "microgrid"]),
    ("Welfare scheme benefits do not reach {pct}% of eligible beneficiaries in {state}.", ["SDG 16", "SDG 1"], "governance", ["direct benefit transfer", "scheme monitoring"]),
    ("Air quality in {city} exceeds safe levels {pct}% of days.", ["SDG 11", "SDG 13"], "urban", ["air quality monitoring", "pollution alert"]),
    ("Carbon footprint of MSMEs in {state} is unmeasured.", ["SDG 13", "SDG 8"], "environment", ["carbon accounting", "MSME sustainability"]),
    ("UPI fraud is increasing in {state}, with elderly people losing savings.", ["SDG 16", "SDG 8"], "fintech", ["fraud detection", "payment security"]),
    ("Disaster early warning systems in {state} do not reach last-mile communities.", ["SDG 13", "SDG 11"], "safety", ["disaster alert", "multilingual warning"]),
]

STATES = ["Uttar Pradesh","Bihar","Rajasthan","Madhya Pradesh","Maharashtra","Tamil Nadu","Karnataka","Odisha","Jharkhand","Assam","Gujarat","Punjab","Haryana","West Bengal"]
CITIES = ["Mumbai","Delhi","Bengaluru","Chennai","Hyderabad","Pune","Ahmedabad","Kolkata","Jaipur","Lucknow","Surat","Bhopal"]
CROPS = ["wheat","paddy","cotton","sugarcane","pulses","onion","tomato"]
SUBJECTS = ["mathematics","science","English","coding","vocational skills"]
SERVICES = ["pension","ration","healthcare","education","employment","housing"]

dataset = []
pid = 1

for template, sdgs, domain, ideas in TEMPLATES:
    for _ in range(17):
        state = random.choice(STATES)
        city = random.choice(CITIES)
        pct = random.randint(20, 65)
        dist = random.randint(10, 80)
        crop = random.choice(CROPS)
        subject = random.choice(SUBJECTS)
        service = random.choice(SERVICES)

        try:
            problem = template.format(state=state, city=city, pct=pct, dist=dist, crop=crop, subject=subject, service=service)
        except KeyError:
            problem = template

        dataset.append({
            "id": f"P{pid:04d}",
            "problem_statement": problem,
            "domain": domain,
            "suggested_sdgs": sdgs,
            "project_ideas": ideas,
            "state": state,
            "tech_tags": random.sample(["Python","ML","React","FastAPI","IoT","GIS","NLP","Bhashini","Blockchain","Flutter"], 3)
        })
        pid += 1

random.shuffle(dataset)
print(f"Generated {len(dataset)} problems")

with open("D:/Ideact/backend/data/hackathon_dataset.json", "w") as f:
    json.dump({"problems": dataset, "total": len(dataset)}, f, indent=2)

print("hackathon_dataset.json created successfully!")