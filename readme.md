VIX-DASHBOARD-MAIN/
│
├── templates/
│   ├── dashboard.html
│
├── vix_engine/
│   ├── phase1_data_engine.py
│   ├── phase2_structure_engine.py
│   ├── phase3_regime_engine.py
│   ├── phase4_analog_engine.py
│   ├── phase5_expectancy_engine.py
│   └── phase6_daily_report.py
│
├── reqs.txt
├── server.py
└── vix voxx seasonal.xlsx


port- 5002 for local testing
# 1. Navigate to the dashboard folder
cd dashboard

# 2. Create a virtual environment 
python -m venv .venv 
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r reqs.txt
```

---

## Running

```bash
python server.py
```
