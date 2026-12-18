# RL-Guided Customer Support Agent

**Course:** Reinforcement Learning, ENSIA — Spring 2026

**Team:** Safia Bokreta, Nesrine Bouzid, Besmala Djebari, Chahinez Khaled, Safia Tifour

This repository implements a hybrid customer-support system in which a **Proximal Policy Optimization (PPO)** agent learns high-level dialogue actions (greet, gather information, apologize, resolve, escalate, etc.), while **Mistral-7B** (via Ollama) generates natural-language utterances. The project includes a simulated support environment, training pipeline, comparative evaluation against baselines, and an optional React chat front-end.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Training the RL Agent](#training-the-rl-agent)
- [Running Evaluation](#running-evaluation)
- [Results Summary](#results-summary)
- [Citation and References](#citation-and-references)
- [License](#license)

---

## Overview

### Problem

Multi-turn customer support requires sequential decisions under business rules: collect mandatory fields, de-escalate angry users, never resolve fraud cases directly, and close conversations efficiently. Pure LLM prompting often produces fluent but procedurally incorrect behavior (e.g., endless `provide_info` without resolution).

### Approach

| Component | Description |
|-----------|-------------|
| **Environment** | 690 scripted scenarios, 11 issue types, sentiment dynamics, slot filling |
| **RL algorithm** | PPO with actor–critic, GAE, action masking, curriculum learning |
| **LLM** | Mistral-7B local inference through Ollama for response generation |
| **Baselines** | Mistral-only; rule-based policy + Mistral |
| **Evaluation** | 20 held-out test scenarios; quantitative metrics + Gemini qualitative judge |

### Architecture

```
Customer (simulated)  →  State encoder (110-d)  →  PPO policy  →  Dialogue act
                                                              ↓
                                                    Mistral-7B (natural language)
```

---

## Repository Structure

```
.
├── README.md
├── report/                          # LaTeX report (compile in Overleaf)
│   ├── main.tex
│   ├── references.bib
│   └── figures/
├── scripts/
│   └── merge_and_stats.py           # Build merged_scenarios.json from sources
├── data/
│   ├── merged_scenarios.json        # 690 training scenarios
│   ├── dataset_statistics.md
│   └── DATA_GENERATION_PROMPT.txt   # Scenario authoring specification
├── docs/
│   └── report.pdf
├── demo/
│   └── vid_demo.mp4
├── src/
│   ├── Evaluation/
│   │   ├── rl_agent.py              # PPO training, environment, reward
│   │   ├── training_results.json    # Documented v3 training metrics
│   │   ├── trained_agent.pt         # Saved policy (after training)
│   │   ├── plots/                   # training_curves.png (after training)
│   │   ├── agent_runner.py          # 3-agent comparison on test set
│   │   ├── compute_metrics.py
│   │   ├── gemini_judge.py
│   │   ├── test_scenarios.json      # 20 test cases (TC_01–TC_20)
│   │   ├── results/
│   │   └── dashboard_final.html
│   ├── models/
│   └── App.js
└── public/
```

---

## Requirements

### Python (training and evaluation)

- Python 3.9+
- PyTorch
- NumPy, Matplotlib
- `requests` (Ollama API)

```bash
pip install torch numpy matplotlib requests
```

### Ollama (LLM inference)

- [Ollama](https://ollama.com/) installed and running
- Model pulled: `ollama pull mistral:7b`

### Node.js (optional React UI)

- Node.js 18+
- npm

### LaTeX (optional, for PDF report)

- MiKTeX or TeX Live (`pdflatex`, `bibtex`)

---

## Installation

```bash
git clone <repository-url>
cd RL-LLM-AGENT-main

# Python dependencies
pip install torch numpy matplotlib requests

# Start Ollama and pull Mistral
ollama serve
ollama pull mistral:7b

# Optional: React front-end
npm install
```

---

## Quick Start

### 1. Verify Ollama

```bash
python src/models/main.py
```

### 2. Train the PPO agent (optional; produces `trained_agent.pt`)

```bash
cd src/Evaluation
python rl_agent.py
```

Training runs 5000 episodes and writes plots to `src/Evaluation/plots/`.

### 3. Run three-agent evaluation

```bash
cd src/Evaluation
python agent_runner.py
python compute_metrics.py
```

Results are written to `src/Evaluation/results/`.

### 4. Open the results dashboard

Open `src/Evaluation/dashboard_final.html` in a browser (after metrics are generated).

---

## Training the RL Agent

The training script `src/Evaluation/rl_agent.py` implements:

- **Algorithm:** PPO (clip $\epsilon=0.2$, GAE $\lambda=0.95$, $\gamma=0.95$)
- **Network:** Actor–critic MLP, 256 hidden units, 110-d state
- **Episodes:** 5000 (configurable via `NUM_EPISODES`)
- **Split:** 80% train / 20% holdout per issue type
- **Curriculum:** Easy sentiments for first 700 episodes

Key design choices:

- Shaped reward for slot progress, sentiment improvement, and policy violations
- Dynamic action masking (sentiment-gated resolve, fraud escalation rules)
- Cosine learning-rate decay after episode 1500
- Huber value loss and rare-action exploration guard

```bash
cd src/Evaluation
python rl_agent.py
```

Artifacts:

| File | Description |
|------|-------------|
| `trained_agent.pt` | Saved policy weights |
| `plots/training_curves.png` | Reward, success, length, loss |
| `plots/demo_*.png` | Per-scenario demo traces |

---

## Running Evaluation

### Quantitative comparison

```bash
cd src/Evaluation
python agent_runner.py      # Runs Mistral-only, Rule-based, RL+Mistral on TC_01–TC_20
python compute_metrics.py   # Builds results/metrics.json
```

### Qualitative judging (requires Gemini API key)

Configure your API key in `gemini_judge.py`, then:

```bash
python gemini_judge.py
python compute_metrics.py
```

### Interactive dashboard

Serve or open `dashboard_final.html` to explore per-scenario transcripts and charts.

---

## Results Summary

### PPO training (simulated environment, 690 scenarios)

| Split | Success | Avg. reward | Avg. turns |
|-------|---------|-------------|------------|
| Train (552) | 88.0% | +4.25 | 3.69 |
| Holdout (138) | **89.9%** | +4.31 | 3.75 |

Holdout performance matching or exceeding train indicates the policy generalises. Full per-issue breakdown is in `src/Evaluation/training_results.json`.

### Hybrid LLM evaluation (20 test scenarios)

Evaluation on **20 held-out test scenarios** (see `report/main.tex` for full analysis):

| Metric | Mistral-Only | Rule-Based + Mistral | RL + Mistral |
|--------|:------------:|:--------------------:|:------------:|
| Success rate | 100%* | 75.0% | **85.0%** |
| Slots complete | 15.0% | 100% | 100% |
| Avg. turns | 7.65 | 4.45 | 4.55 |
| Max-turn timeout | 95% | 0% | 0% |
| Hard scenario success | 100%* | 50.0% | **83.3%** |
| Qualitative composite (Gemini) | **4.22** | 4.16 | 4.18 |

\*Mistral-only “success” is misleading: the agent rarely terminates and mostly repeats `provide_info` without completing required slots.

**Takeaway:** RL improves procedural correctness and hard-case robustness while keeping conversational quality comparable to baselines.

---

## Citation and References

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
- Schulman et al., *Generalized Advantage Estimation*, 2016
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed.

See `report/references.bib` for the complete bibliography used in the written report.
---

## License

This project was developed for coursework at ENSIA. Contact the authors for reuse outside the course context.


