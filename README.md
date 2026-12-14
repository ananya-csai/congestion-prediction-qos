<div align="center">

# 🌐 Network Congestion Prediction & QoS Routing

**Predict which links will be congested in the next few minutes, then reroute traffic before it happens.**

![Python](https://img.shields.io/badge/Python-3-264653?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-2a9d8f?style=flat-square&logo=scikit-learn&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-routing-457b9d?style=flat-square&logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-Abilene%20%2B%20G%C3%89ANT-f4a261?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-e9c46a?style=flat-square)

<sub>Computer Networks Laboratory paper · Manipal University Jaipur<br/>
Ananya Shukla & Dr. Praneet Saurabh, Department of CSE</sub>

</div>

---

## 📌 In short

Paper: *"Machine Learning-Based Network Congestion Prediction and Intelligent Traffic Optimization for QoS Enhancement"*

- **Real traffic:** ~59k measured traffic matrices from two backbone networks, Abilene (12 nodes) and GÉANT (23 nodes)
- **Prediction:** a Random Forest predicts which links will reach ≥ 80% utilisation in the next interval
- **Routing:** those predictions drive a capacity-aware rerouting step in NetworkX
- **Fair comparison:** static shortest path vs reactive vs predictive vs an oracle that already knows the future, at three traffic loads, with ablations and day-level Wilcoxon tests

> **Real or simulated?** The traffic demands are real measurements. Link capacities, routing, delay (M/M/1) and loss (fluid overflow) are simulated.

## 📊 Results at a glance

Medium load (×1.0), test period. *Congested intervals* = share of time steps where at least one link is ≥ 80% full.

| Network | Routing | Congested intervals | Mean max-link utilisation |
|:--|:--|:--:|:--:|
| Abilene | Static shortest path | 32.6% | 0.972 |
| | Reactive | 21.8% | 0.934 |
| | **Predictive (RF)** | **21.7%** | **0.934** |
| | Oracle (upper bound) | 16.9% | 0.929 |
| GÉANT | Static shortest path | 38.4% | 0.768 |
| | Reactive | 11.5% | 0.704 |
| | **Predictive (RF)** | **11.0%** | **0.704** |
| | Oracle (upper bound) | 6.3% | 0.700 |

<p align="center">
  <img src="outputs/figures/fig_routing_by_load.png" width="95%" alt="Routing results at low, medium and high load for both networks">
</p>

**What this shows**

- Rerouting clearly beats static routing: congested intervals drop by about a third on Abilene and by about 70% on GÉANT.
- At a one-step horizon, predictive and reactive rerouting end up almost the same. Most differences between them are not statistically significant at medium load.
- In F1 the Random Forest is close to the simple "nothing changes" baseline (0.86 vs 0.86 on Abilene). Its real advantage is ranking risky links: PR-AUC 0.93 vs 0.74.

Full numbers are in [`outputs/results/`](outputs/results/) and all figures are in [`outputs/figures/`](outputs/figures/).

## 🚀 Quick start

```bash
git clone https://github.com/ananya-csai/congestion-prediction-qos.git
cd congestion-prediction-qos
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

python get_data.py             # download the datasets (one time, ~115 MB)
python run_experiments.py      # every experiment in the paper (~25 min on 2 cores)
python analyze.py              # statistics + LaTeX tables -> outputs/results/
python make_figures.py         # figures                    -> outputs/figures/
```

`python run_experiments.py --quick` only checks that the pipeline runs; its numbers are not used in the paper.

<details>
<summary><b>Run single steps</b></summary>
<br/>

| Command | What it does |
|---|---|
| `python data_loader.py --dataset abilene` | Loads data and prints a topology summary |
| `python features.py --dataset abilene --scale 1.0` | Builds features and labels, with a chronological split |
| `python train_model.py --dataset abilene --scale 1.0` | Trains persistence, logistic regression and Random Forest |
| `python route_optimizer.py --dataset abilene --scale 1.0` | Runs the routing simulation (static / reactive / predictive / oracle) |
| `streamlit run dashboard.py` | Optional result browser (`pip install streamlit` first) |

Use `--dataset geant` for the second network and `--scale 0.8 / 1.0 / 1.25` for low, medium and high load.

</details>

## 🗂️ Dataset

The data is not stored here. `get_data.py` downloads it from the public repository of Yuan et al. (arXiv:2411.19493): <https://github.com/Y-debug-sys/DTM/tree/main/Data>

| File | Network | Content |
|---|---|---|
| `abilene_tm.csv`, `abilene_rm.csv` | Abilene (Internet2) | 48,384 traffic matrices, 5-minute intervals, 1 Mar – 4 Sep 2004 |
| `geant_tm.csv`, `geant_rm.csv` | GÉANT | 10,772 traffic matrices, 15-minute intervals |

Original sources: Abilene, Y. Zhang ([link](https://www.cs.utexas.edu/~yzhang/research/AbileneTM/)); GÉANT, Uhlig et al., *ACM SIGCOMM CCR* 36(1), 2006.

## ⚙️ Experiment settings

All settings live in [`experiments.json`](experiments.json).

| Setting | Value |
|---|---|
| Networks | Abilene, GÉANT |
| Loads | ×0.8 (low), ×1.0 (medium), ×1.25 (high) |
| Prediction horizon | 1 interval |
| Congestion threshold θ | 0.8 |
| Random Forest | 150 trees, max depth 14, seed 42 |
| Rerouting | α = 5, safety margin δ = 0.1 |

## 🔒 How data leakage is prevented

- Chronological split: 70% train, 10% validation, 20% test, with a gap of *h* steps before each boundary
- Outlier cap and link capacity come from training data only
- The decision threshold is tuned on validation data only, and the test period is used once
- Features use data up to time *t* only; the label is for time *t + h*

## 📁 Repository layout

```
config.py            all settings
get_data.py          dataset download
data_loader.py       loading + topology rebuild
network.py           routing and link-load helpers
features.py          features, labels, split
train_model.py       models and prediction metrics
route_optimizer.py   rerouting simulation and QoS metrics
run_experiments.py   runs the full experiment grid
analyze.py           statistics and LaTeX tables
make_figures.py      figures
dashboard.py         optional Streamlit viewer
templates/           empty result-table templates
outputs/             recorded results, tables, figures, run log
```

## 📄 License

MIT, see [`LICENSE`](LICENSE).
