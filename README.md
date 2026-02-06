# GUARDIAN: AI-Powered Risk Prioritization System

Early intervention system for cybercrime complaints and public event risks.

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run Application
```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

### Generate Fresh Data (Optional)
```bash
python data_generator.py
```

## System Overview

GUARDIAN prioritizes cybercrime complaints and public event risks using:

- **Coordination Detection**: Identifies coordinated campaigns via text similarity and temporal clustering
- **Risk Scoring**: Explainable 5-factor model (Severity, Financial, Vulnerability, Coordination, Escalation)
- **Transparency**: Every prediction includes confidence score and justification
- **Ethics-First**: Human-in-the-loop design, bias monitoring, no individual targeting

## Key Features

1. **Risk Heatmap**: Geographic visualization of threats
2. **Priority Queue**: Ranked list with expandable details
3. **Explainability Panel**: Full breakdown of risk factors
4. **Ethics Dashboard**: Limitations, bias monitoring, safeguards

## Tech Stack

- Python 3.8+
- Streamlit (UI)
- Sentence-Transformers (embeddings)
- NetworkX (coordination graphs)
- Plotly (visualizations)

## Demo Data

System includes 300 synthetic events with:
- 15 coordinated clusters
- Multiple categories (fraud, scam, protest, violence)
- 10 cities across India
- Financial impact ranges
- Victim demographics

## Limitations

- Uses synthetic demo data
- ~15-25% false positive rate expected
- Requires human review for all HIGH-risk flags
- Cannot understand context or sarcasm
- Needs regular bias audits

## License

Educational/Hackathon use only.
