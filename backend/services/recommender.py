"""
services/recommender.py
──────────────────────────────────────────────────────────────────────────────
Rule-based + similarity-driven idea generation and roadmap building.

No external APIs — everything is derived from:
  - The SDG knowledge base
  - The dataset's similar problems
  - Domain heuristics encoded in this file
──────────────────────────────────────────────────────────────────────────────
"""

from typing import List, Dict, Any

# ── Domain → Tech Stack templates ────────────────────────────────────────────
DOMAIN_TECH_STACKS: Dict[str, List[str]] = {
    "agriculture": ["Python", "FastAPI", "TensorFlow/Keras", "React Native",
                    "MongoDB", "ICAR soil datasets", "API Setu", "AGMARKNET API",
                    "Leaflet.js (GIS)", "SMS Gateway (USSD fallback)"],
    "healthcare":  ["Python", "FastAPI", "scikit-learn", "React / Flutter",
                    "PostgreSQL", "eSanjeevani API", "Co-WIN API",
                    "TensorFlow Lite (edge AI)", "Twilio (SMS OTP)"],
    "education":   ["Python", "FastAPI", "NLTK / spaCy", "React / Expo",
                    "SQLite (offline-first)", "Bhashini API",
                    "OpenStreetMap", "WebRTC (video call)"],
    "water":       ["Python", "FastAPI", "IoT (Raspberry Pi / ESP32)",
                    "InfluxDB (time-series)", "Grafana", "MQTT",
                    "Jal Jeevan Mission API", "React dashboard"],
    "energy":      ["Python", "FastAPI", "IoT sensors", "InfluxDB",
                    "ML forecasting (LSTM)", "React", "MNRE datasets",
                    "Open Weather API (local)"],
    "governance":  ["Python", "FastAPI", "Blockchain (Hyperledger Fabric)",
                    "React", "PostgreSQL", "DigiLocker API",
                    "Aadhaar eKYC", "UMANG SDK"],
    "urban":       ["Python", "FastAPI", "React", "PostgreSQL",
                    "GTFS (transit)", "OpenStreetMap / Ola Maps",
                    "IoT (air quality sensors)", "Streamlit dashboard"],
    "environment": ["Python", "FastAPI", "Satellite imagery (Sentinel-2)",
                    "Google Earth Engine", "PyTorch", "React",
                    "ISRO Bhuvan API", "GeoServer"],
    "fintech":     ["Python", "FastAPI", "ML (XGBoost)", "React Native",
                    "PostgreSQL", "Razorpay API", "UPI Deep Link",
                    "RBI sandbox", "JWT Auth"],
    "safety":      ["Python", "FastAPI", "React Native", "WebSocket",
                    "PostgreSQL", "Twilio SMS", "Google Maps API",
                    "PyTorch (CV)", "112 Emergency API"],
    "general":     ["Python", "FastAPI", "React", "PostgreSQL",
                    "scikit-learn", "Docker", "NGINX"],
}

# ── Domain → Feature templates ────────────────────────────────────────────────
DOMAIN_FEATURES: Dict[str, List[str]] = {
    "agriculture": [
        "Real-time mandi price alerts via SMS/WhatsApp",
        "AI-driven crop disease detection from smartphone photos",
        "Weather forecast integration with regional language alerts",
        "Soil health recommendations based on test reports",
        "Farmer-to-buyer direct marketplace with geolocation",
        "Offline-first mobile app for low-connectivity areas",
        "Integration with PM Kisan and Fasal Bima portals",
    ],
    "healthcare": [
        "Video/audio teleconsultation with licensed doctors",
        "ASHA worker digital health record management",
        "AI-assisted preliminary diagnosis from symptoms",
        "Medicine authenticity verification via QR/barcode",
        "Multilingual patient onboarding (10+ Indian languages)",
        "Integration with Ayushman Bharat beneficiary database",
        "Offline sync for PHC workers in low-bandwidth areas",
    ],
    "education": [
        "AI-powered adaptive learning paths per student level",
        "Content in 12 regional languages via Bhashini API",
        "Offline content delivery for no-internet schools",
        "Real-time dropout risk prediction dashboard for teachers",
        "Gamified practice for competitive exams (JEE/NEET/UPSC)",
        "Parent engagement portal with progress notifications",
        "Integration with DIKSHA content library",
    ],
    "water": [
        "Real-time water quality monitoring with IoT sensors",
        "Contamination alert system with SMS notifications",
        "Pipeline leakage detection using pressure analytics",
        "Groundwater level dashboard for farmers",
        "Integration with Jal Jeevan Mission data portal",
        "Predictive analytics for water demand forecasting",
        "Community grievance reporting for water supply issues",
    ],
    "energy": [
        "Real-time solar panel performance monitoring",
        "Peer-to-peer green energy trading marketplace",
        "Energy consumption analytics with saving recommendations",
        "Microgrid management for rural communities",
        "Predictive maintenance alerts for solar assets",
        "Integration with MNRE subsidy portal",
        "Carbon footprint calculator for households",
    ],
    "governance": [
        "One-click document verification via DigiLocker",
        "Grievance submission and real-time tracking portal",
        "Transparent public expenditure dashboard",
        "Blockchain-backed tamper-proof land registry",
        "Multilingual citizen helpdesk with AI chatbot",
        "Integration with UMANG app ecosystem",
        "Automated eligibility checker for 50+ govt schemes",
    ],
    "urban": [
        "AI-powered traffic signal optimisation",
        "Real-time public transport tracking (GTFS)",
        "Citizen pothole and civic issue reporting",
        "Smart waste bin fill-level monitoring",
        "Hyperlocal AQI dashboard with health advisories",
        "Urban heat island mapping with satellite data",
        "Parking availability prediction system",
    ],
    "environment": [
        "Satellite-based deforestation change detection",
        "Wildlife movement tracking with camera trap AI",
        "River pollution level monitoring dashboard",
        "Carbon credit calculation for MSMEs",
        "Biodiversity hotspot mapping and alerting",
        "Citizen science platform for environmental data collection",
        "Forest fire early warning using satellite thermal data",
    ],
    "fintech": [
        "Alternative credit scoring using transaction history",
        "UPI fraud detection with ML anomaly detection",
        "Digital SHG treasury management for women groups",
        "Low-cost remittance for migrant workers",
        "Crop insurance claim automation with satellite data",
        "Financial literacy chatbot in regional languages",
        "Government subsidy direct benefit transfer tracker",
    ],
    "safety": [
        "Real-time SOS alert with live location sharing",
        "Safe route recommendation using historical incident data",
        "AI-powered CCTV anomaly detection for public spaces",
        "Disaster early warning with multilingual broadcasts",
        "Ambulance dispatch optimisation with live traffic",
        "Cyberbullying detection in school digital platforms",
        "Community watch network with verified alert system",
    ],
}

# ── Domain → Week-wise roadmap templates ──────────────────────────────────────
ROADMAP_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "agriculture": [
        {"week": 1, "phase": "Foundation", "tasks": [
            "Define exact problem scope (e.g., mandi prices vs crop disease vs irrigation)",
            "Set up FastAPI backend, React frontend, MongoDB",
            "Download and preprocess AGMARKNET/IMD/ICAR datasets",
            "Design database schema for farmers, crops, transactions",
        ], "deliverable": "Backend scaffold + DB schema + data pipeline"},
        {"week": 2, "phase": "Core ML", "tasks": [
            "Train crop disease classifier on plant-disease dataset",
            "Integrate AGMARKNET API for real-time mandi prices",
            "Build farmer registration with Aadhaar-lite KYC",
            "Implement SMS/WhatsApp alert gateway",
        ], "deliverable": "Working disease classifier + price API integration"},
        {"week": 3, "phase": "Features + UI", "tasks": [
            "Build React Native / PWA farmer-facing app",
            "Implement multilingual UI (Hindi + 3 regional languages via Bhashini)",
            "Add offline-first caching for low-connectivity",
            "Integrate soil health card data upload",
        ], "deliverable": "Working mobile app with core features"},
        {"week": 4, "phase": "Integration + Testing", "tasks": [
            "End-to-end testing with real farmer personas",
            "Load testing (simulate 1000 concurrent users)",
            "Integrate with PM Kisan beneficiary list",
            "Prepare SIH pitch deck and demo video",
        ], "deliverable": "Production-ready MVP + demo"},
    ],
    "healthcare": [
        {"week": 1, "phase": "Foundation", "tasks": [
            "Define patient journey: registration → consultation → prescription → follow-up",
            "Set up FastAPI, React/Flutter, PostgreSQL",
            "Integrate eSanjeevani teleconsultation API credentials",
            "Design HIPAA-lite data model for Indian healthcare context",
        ], "deliverable": "Tech setup + patient data schema"},
        {"week": 2, "phase": "Core Features", "tasks": [
            "Build doctor and ASHA worker registration + profile",
            "Implement video/audio consultation module (WebRTC)",
            "Train symptom-to-disease classifier (ICD-10 dataset)",
            "Build offline-sync health record for ASHA workers",
        ], "deliverable": "Core teleconsultation + symptom checker"},
        {"week": 3, "phase": "Intelligence + UI", "tasks": [
            "Add AI prescription suggestion (rule-based for MVP)",
            "Multilingual patient onboarding (Bhashini API)",
            "Build ASHA worker dashboard with village health map",
            "Integrate Ayushman Bharat eligibility verification",
        ], "deliverable": "Full-featured patient and ASHA app"},
        {"week": 4, "phase": "Security + Demo", "tasks": [
            "Implement AES-256 data encryption for health records",
            "Add role-based access control (patient/doctor/ASHA/admin)",
            "Conduct UAT with 5 simulated users",
            "Record 2-minute demo video for submission",
        ], "deliverable": "Secure, demo-ready MVP"},
    ],
    "general": [
        {"week": 1, "phase": "Foundation", "tasks": [
            "Finalise problem scope and solution hypothesis",
            "Set up backend (FastAPI), frontend (React), database (PostgreSQL/MongoDB)",
            "Design data models and API contracts",
            "Identify relevant Indian government APIs and datasets",
        ], "deliverable": "Project scaffold + API design doc"},
        {"week": 2, "phase": "Core Development", "tasks": [
            "Build primary data collection and storage pipeline",
            "Develop core ML/AI feature (classification, prediction, or recommendation)",
            "Build basic UI for primary user flow",
            "Integrate at least one government API (API Setu / Bhashini / DigiLocker)",
        ], "deliverable": "Working core feature end-to-end"},
        {"week": 3, "phase": "Features + Polish", "tasks": [
            "Add secondary features (notifications, dashboard, analytics)",
            "Implement multilingual support (min. Hindi + English)",
            "Add offline/low-bandwidth fallback",
            "Write unit tests for critical paths",
        ], "deliverable": "Feature-complete application"},
        {"week": 4, "phase": "Launch Prep", "tasks": [
            "Deploy on cloud (AWS/Azure/GCP India region) or package for demo",
            "Conduct user testing with representative users",
            "Create SIH-format pitch deck (10 slides)",
            "Record 2-min demo video showing impact numbers",
        ], "deliverable": "Deployed MVP + pitch materials"},
    ],
}

# Add missing domains pointing to 'general' template
for _dom in ["water", "energy", "governance", "urban", "environment", "fintech", "safety", "education"]:
    if _dom not in ROADMAP_TEMPLATES:
        ROADMAP_TEMPLATES[_dom] = ROADMAP_TEMPLATES["general"]


# ── Public API ────────────────────────────────────────────────────────────────

def generate_ideas(
    problem_statement: str,
    predicted_sdgs: List[Dict[str, Any]],
    similar_problems: List[Dict[str, Any]],
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """
    Synthesise project ideas from:
      1. The SDG labels predicted for this problem
      2. Project ideas harvested from the top similar problems in the dataset
      3. Domain-specific feature and tech-stack templates

    Args:
        problem_statement: Raw user input.
        predicted_sdgs:    Output of predict.py → predict_sdgs()
        similar_problems:  Output of similarity.py → find_similar_problems()
        top_n:             How many ideas to return.

    Returns:
        List of idea dicts.
    """
    # ── Determine primary domain ──────────────────────────────────────────
    domain = "general"
    if similar_problems:
        # Use the domain of the most similar problem
        domain = similar_problems[0].get("domain", "general")

    # ── Collect project idea seeds from dataset ───────────────────────────
    raw_seeds: List[str] = []
    for sp in similar_problems:
        raw_seeds.extend(sp.get("project_ideas", []))

    # Deduplicate while preserving order
    seen: set = set()
    seeds: List[str] = []
    for s in raw_seeds:
        if s.lower() not in seen:
            seeds.append(s)
            seen.add(s.lower())

    # ── Build the SDG context string ──────────────────────────────────────
    sdg_labels = [s["sdg"] for s in predicted_sdgs[:3]]
    sdg_context = ", ".join(sdg_labels) if sdg_labels else "general SDGs"

    # ── Generate idea objects ─────────────────────────────────────────────
    tech_stack = DOMAIN_TECH_STACKS.get(domain, DOMAIN_TECH_STACKS["general"])
    features   = DOMAIN_FEATURES.get(domain, DOMAIN_FEATURES.get("general",  []))

    ideas: List[Dict[str, Any]] = []

    # Idea 1 — Primary solution derived from the top dataset seed
    primary_seed = seeds[0] if seeds else domain + " solution"
    ideas.append({
        "title":       _title_case(primary_seed),
        "description": (
            f"An AI-driven {domain} platform addressing the problem by leveraging "
            f"{sdg_context}. Built with Indian government API integrations and "
            f"designed for Bharat-scale deployment, including low-connectivity regions."
        ),
        "features":    features[:5],
        "tech_stack":  tech_stack[:6],
        "sdg_alignment": sdg_labels,
        "india_scheme_fit": _map_to_scheme(domain),
        "hackathon_fit": "High — directly addresses SIH/Kavach problem categories",
        "complexity": "Medium (4-week MVP)",
    })

    # Idea 2 — Mobile/offline-first variant
    if len(seeds) > 1:
        second_seed = seeds[1]
    else:
        second_seed = "mobile app for " + (seeds[0] if seeds else domain)

    ideas.append({
        "title":       _title_case("Mobile-first " + second_seed),
        "description": (
            f"A progressive web app (PWA) / React Native solution delivering "
            f"offline-first {domain} services to users in rural and semi-urban India. "
            f"Syncs data when connectivity is available; works on 2G via USSD fallback."
        ),
        "features":    features[2:7],
        "tech_stack":  ["React Native / Expo", "SQLite (offline)", "FastAPI",
                         "Bhashini (multilingual)", "MQTT (sync)"],
        "sdg_alignment": sdg_labels,
        "india_scheme_fit": _map_to_scheme(domain),
        "hackathon_fit": "High — offline-first scores well in rural impact categories",
        "complexity": "Medium-High (requires offline sync architecture)",
    })

    # Idea 3 — Data / dashboard / analytics angle
    ideas.append({
        "title":       f"{domain.title()} Intelligence Dashboard",
        "description": (
            f"A real-time analytics and decision-support platform for government "
            f"officials and NGOs working in {domain}. Aggregates data from multiple "
            f"sources, applies ML to identify hotspots, and generates actionable reports "
            f"aligned with {sdg_context}."
        ),
        "features":    [
            "Interactive choropleth maps with district-level drill-down",
            "AI-generated weekly insight reports",
            "Anomaly detection with automated alert routing",
            "CSV / PDF export for government reporting",
            f"Integration with Open Government Data (data.gov.in) for {domain}",
        ],
        "tech_stack":  ["Python", "FastAPI", "React", "Recharts / D3.js",
                         "PostgreSQL", "Pandas", "Streamlit (admin)"],
        "sdg_alignment": sdg_labels,
        "india_scheme_fit": _map_to_scheme(domain),
        "hackathon_fit": "Very High — data-driven governance is an SIH priority theme",
        "complexity": "Medium (dashboard-heavy, less ML complexity)",
    })

    return ideas[:top_n]


def generate_roadmap(
    problem_statement: str,
    domain: str,
    predicted_sdgs: List[Dict[str, Any]],
    duration_weeks: int = 4,
    tech_stack: str = None,
    team_size: str = None,
) -> Dict[str, Any]:
    """
    Generate a week-by-week execution roadmap for the project.

    Uses:
      - Domain-specific roadmap templates
      - SDG labels to customise milestones
      - Duration parameter (default 4 weeks = standard hackathon sprint)

    Returns:
        Dict with 'weeks' list and metadata.
    """
    domain = domain.lower().strip() if domain else "general"
    template = ROADMAP_TEMPLATES.get(domain, ROADMAP_TEMPLATES["general"])

    sdg_labels = [s["sdg"] for s in predicted_sdgs[:2]] if predicted_sdgs else []

    # Trim or extend the roadmap to match requested duration
    # weeks = template[:duration_weeks]
    # while len(weeks) < duration_weeks:
    #     weeks.append({
    #         "week": len(weeks) + 1,
    #         "phase": "Extended Sprint",
    #         "tasks": [
    #             "Address user feedback from previous sprint",
    #             "Scale infrastructure for production load",
    #             "Add advanced analytics and reporting",
    #             "Prepare partnership outreach to relevant govt. dept.",
    #         ],
    #         "deliverable": "Improved MVP with scale-readiness",
    #     })




    # Trim or extend the roadmap to match requested duration
    weeks = template[:duration_weeks]

    # Extend if needed
    while len(weeks) < duration_weeks:
        weeks.append({
            "week": len(weeks) + 1,
            "phase": "Extended Sprint",
            "tasks": [
                "Address user feedback from previous sprint",
                "Scale infrastructure for production load",
                "Add advanced analytics and reporting",
                "Prepare partnership outreach to relevant govt. dept.",
            ],
            "deliverable": "Improved MVP with scale-readiness",
        })

    # 🔥 Dynamic customization
    for w in weeks:
        if tech_stack:
            w["tasks"].append(f"Set up development environment using {tech_stack}")
            w["tasks"].append(f"Implement core features using {tech_stack}")

        if team_size:
            w["tasks"].append(f"Divide tasks among team of {team_size}")
            w["tasks"].append("Assign roles: frontend, backend, ML, testing")

    # ✅ RETURN MUST BE OUTSIDE LOOP
    return {
        "domain":          domain,
        "sdg_alignment":   sdg_labels,
        "total_weeks":     len(weeks),
        "timeline":        f"{duration_weeks}-week hackathon sprint",
        "team_structure":  _suggest_team(domain),
        "weeks":           weeks,
        "key_risks":       _identify_risks(domain),
        "india_apis_to_use": _suggest_apis(domain),
        "mvp_definition":  (
            f"A working web/mobile prototype addressing the core {domain} problem, "
            f"with at least one Indian government API integrated, multilingual support, "
            f"and a live demo with at least 3 real or simulated user journeys."
        ),
    }


# ── Private helpers ───────────────────────────────────────────────────────────

def _title_case(s: str) -> str:
    """Convert a snake/space string to Title Case."""
    return " ".join(w.capitalize() for w in s.split())


def _map_to_scheme(domain: str) -> List[str]:
    """Return relevant Indian government schemes for a domain."""
    SCHEME_MAP = {
        "agriculture": ["PM Kisan", "Fasal Bima Yojana", "e-NAM", "Soil Health Card"],
        "healthcare":  ["Ayushman Bharat", "NHM", "eSanjeevani", "Co-WIN"],
        "education":   ["NEP 2020", "DIKSHA", "PM eVIDYA", "Samagra Shiksha"],
        "water":       ["Jal Jeevan Mission", "Namami Gange", "AMRUT"],
        "energy":      ["PM Kusum", "Saubhagya", "UJJWALA Yojana"],
        "governance":  ["Digital India", "UMANG", "DigiLocker", "e-Courts"],
        "urban":       ["Smart Cities Mission", "AMRUT", "Swachh Bharat"],
        "environment": ["Green India Mission", "LiFE Mission", "NAPCC"],
        "fintech":     ["PM Mudra", "Stand Up India", "JAM Trinity"],
        "safety":      ["Nirbhaya Fund", "112 India", "Suraksha Setu"],
    }
    return SCHEME_MAP.get(domain, ["Digital India", "Make in India"])


def _suggest_team(domain: str) -> List[Dict[str, str]]:
    """Suggest a hackathon team composition for the domain."""
    base = [
        {"role": "ML/AI Engineer",      "responsibility": "Model training, NLP, predictions"},
        {"role": "Backend Developer",   "responsibility": "FastAPI, DB design, API integrations"},
        {"role": "Frontend Developer",  "responsibility": "React/Flutter UI, UX design"},
        {"role": "Domain Expert",       "responsibility": f"Understanding {domain} workflows, user research"},
    ]
    if domain in ["governance", "fintech"]:
        base.append({"role": "Security Engineer", "responsibility": "Auth, encryption, compliance"})
    if domain in ["environment", "agriculture"]:
        base.append({"role": "Data Scientist", "responsibility": "Satellite data, geospatial analysis"})
    return base


def _identify_risks(domain: str) -> List[str]:
    """Identify common risks for the domain and mitigation strategies."""
    RISKS = {
        "agriculture": ["Low-connectivity in rural areas → use offline-first + SMS fallback",
                         "Language barrier → integrate Bhashini from Day 1"],
        "healthcare":  ["Medical data privacy → AES-256 encryption, role-based access",
                         "Doctor adoption → keep UX simple, minimal clicks"],
        "education":   ["Device access for poor students → target 2G + feature phones",
                         "Content quality → partner with NCERT/DIKSHA library"],
        "water":       ["Sensor reliability → add manual fallback data entry",
                         "Data gaps in rural areas → crowdsource with gamification"],
        "general":     ["Scope creep → define MVP strictly in Week 1",
                         "API rate limits → cache aggressively, add retries"],
    }
    return RISKS.get(domain, RISKS["general"])


def _suggest_apis(domain: str) -> List[str]:
    """Suggest relevant Indian government and open APIs."""
    APIS = {
        "agriculture": ["AGMARKNET (mandi prices)", "IMD Weather API", "ICAR datasets",
                         "Fasal Bima API", "PM Kisan API"],
        "healthcare":  ["eSanjeevani API", "Co-WIN API", "Ayushman Bharat API",
                         "ABHA (Aadhaar health ID)"],
        "education":   ["DIKSHA API", "Bhashini API", "UDISE+ dataset",
                         "PM eVIDYA content API"],
        "water":       ["Jal Jeevan Mission API", "WRIS (water resources)", "CGWB groundwater"],
        "energy":      ["MNRE solar atlas", "POSOCO grid data", "CEA electricity stats"],
        "governance":  ["DigiLocker API", "UMANG SDK", "Aadhaar eKYC", "CPGRAMS API",
                         "Open Government Data Platform"],
        "urban":       ["GTFS transit feeds", "Ola Maps API", "CPCB AQI API",
                         "Smart Cities Mission open data"],
        "general":     ["API Setu (gateway)", "Bhashini (NLP/translation)", "DigiLocker",
                         "data.gov.in"],
    }
    return APIS.get(domain, APIS["general"])