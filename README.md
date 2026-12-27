# TRACE

### Financial Network Intelligence

An explainable financial intelligence platform designed to detect money-mule networks and layered transactions through temporal graph analysis, behavioural analytics and machine learning.

## Overview

Traditional transaction monitoring systems often analyse financial transactions independently, overlooking coordinated suspicious activity distributed across multiple accounts.

TRACE is designed to identify concealed financial networks by analysing transaction relationships, historical account behaviour, temporal patterns and multi-hop fund movement.

The platform combines deterministic graph algorithms, machine learning and contextual verification to generate explainable, evidence-backed alerts for financial investigators.

## Core Capabilities

- Small-value transaction pattern detection
- Split-and-merge network identification
- Commission-cut and peel-chain detection
- Fast and slow transaction-chain analysis
- Sleeper-mule account detection
- Test-transfer detection
- Late-night bot-like activity detection
- Circular transaction detection
- Contextual false-positive filtering
- Explainable risk classification
- Interactive transaction network visualisation
- Human-reviewed tiered lien simulation

## System Architecture

```mermaid
flowchart TD
    A[Data Engineering and Behavioural Analysis]
    B[Temporal Graph Intelligence]
    C[Hybrid ML Risk Detection]
    D[Contextual Verification and Explainability]
    E[SQLite Database]
    F[FastAPI Backend]
    G[Investigator Dashboard]

    A --> B
    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

## Technical Approach

### 1. Data Engineering and Behavioural Analysis

- Deterministic synthetic transaction generation
- Transaction ingestion and validation
- Historical account profiling
- Temporal behavioural feature extraction
- Behavioural anomaly detection
- Leakage-safe dataset partitioning

### 2. Temporal Graph Intelligence

- Directed temporal multigraph modelling
- Time-respecting path traversal
- Depth-limited graph search
- FIFO-based fund attribution
- Multi-hop transaction tracing
- Cycle and community analysis
- Suspicious network candidate construction

### 3. Hybrid Machine Learning and Risk Detection

- Integration of behavioural and graph features
- XGBoost-based candidate classification
- Calibrated risk scoring
- Contextual verification of legitimate activity
- Feature-level model explanations
- Transaction-linked supporting and contradicting evidence

### 4. Backend and Investigator Dashboard

- RESTful API architecture
- Interactive financial network visualisation
- Time-ordered transaction analysis
- Evidence-backed investigation interface
- Case management and review workflows
- Human-reviewed tiered lien simulation

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python, JavaScript |
| Data Engineering | Pandas, NumPy |
| Graph Intelligence | NetworkX |
| Machine Learning | XGBoost, scikit-learn |
| Backend | FastAPI, Pydantic |
| Database | SQLite |
| Frontend | React, Vite, Tailwind CSS |
| Network Visualisation | Cytoscape.js |
| API Communication | Axios |
| Testing | Pytest |
| Configuration | YAML |

## Repository Structure

Planned implementation structure:

```text
trace/
├── contracts/       # Shared data contracts
├── data/            # Generated datasets and database
├── pipeline/        # Analysis orchestration
├── m1_data/         # Data engineering
├── behaviour/       # Behavioural and contextual analysis
├── m2_graph/        # Temporal graph intelligence
├── m3_risk/         # Machine learning and risk scoring
├── m4_api/          # Backend services and APIs
├── frontend/        # Investigator dashboard
├── tests/           # Unit and integration tests
├── docs/            # Technical documentation
├── config.yaml      # Centralised configuration
├── requirements.txt
└── README.md
```

## Engineering Principles

- Modular architecture with shared data contracts
- Deterministic and reproducible data generation
- Temporal and scenario-aware dataset partitioning
- Prevention of training and evaluation data leakage
- Configurable detection thresholds
- Pseudonymous account identifiers
- Integer-based monetary computation
- Transaction-level evidence traceability
- Atomic pipeline execution and run isolation
- Separation of analytical computation and API services
- Human oversight of financial decisions

## Evaluation Framework

The system will be evaluated using:

- Precision and recall
- Precision-recall AUC
- False-positive rate
- Confusion matrix
- End-to-end scenario detection recall
- Pattern-specific detection coverage
- Rules-only baseline comparison
- Runtime and memory consumption
- API response latency

Experimental results will be documented following reproducible implementation and validation.

## Development Roadmap

- [ ] Shared contracts and database schema
- [ ] Synthetic data generation and validation
- [ ] Behavioural feature engineering
- [ ] Temporal graph intelligence
- [ ] Hybrid machine learning engine
- [ ] Contextual verification and explainability
- [ ] Backend API integration
- [ ] Investigator dashboard
- [ ] End-to-end testing and evaluation

## Project Status

Under active development.

## Scope and Disclaimer

TRACE is a research-oriented financial intelligence prototype operating on synthetic transaction data.

Risk classifications represent investigative signals rather than definitive determinations of fraudulent activity.

All lien operations are simulations. The system does not interact with real banking infrastructure, modify actual account balances or independently authorise financial enforcement.
