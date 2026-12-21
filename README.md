<div align="center">

<h1>
  <img src="https://api.iconify.design/lucide/shield-check.svg?color=%232563EB" width="32" height="32" align="absmiddle" alt="" />
  &nbsp;ACE: Amount-Conditional, Economically-Calibrated Decision Engine
</h1>

<p>
  <strong>An Amount-Conditional, Economically-Calibrated Decision Engine for Credit-Card Fraud Detection</strong>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://lightgbm.readthedocs.io/"><img src="https://img.shields.io/badge/LightGBM-4.0%2B-02569B?style=for-the-badge&logo=leaflet&logoColor=white" alt="LightGBM" /></a>
  <a href="https://xgboost.readthedocs.io/"><img src="https://img.shields.io/badge/XGBoost-2.0%2B-189AB4?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT License" /></a>
</p>

<p>
  <a href="https://github.com/JavadKhiabani-Dev"><strong>Javad Khiabani</strong></a><sup>1</sup> &nbsp;&bull;&nbsp; <strong>Toktam Ghafarian Mabhoot</strong><sup>2,&ast;</sup>
  <br />
  <sub><sup>1</sup> Khayyam University &nbsp;&nbsp;|&nbsp;&nbsp; <sup>2</sup> SWPS University</sub>
</p>

<p>
  <a href="#key-highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&bull;&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;&bull;&nbsp;
  <a href="#public-benchmark-corpora">Datasets</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#cli-reference">CLI Reference</a>
</p>

</div>

<hr />

<p align="center">
  <em>Official code repository accompanying the manuscript <strong>"ACE: An Amount-Conditional, Economically-Calibrated Decision Engine for Credit-Card Fraud Detection"</strong>. Built for strict temporal integrity, exact <i>O</i>(<i>n</i>) inductive Venn-Abers calibration, and economic net-benefit optimization across six public fraud detection corpora.</em>
</p>

<br />

## <img src="https://api.iconify.design/lucide/layers.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> Key Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>
        <img src="https://api.iconify.design/lucide/circle-dollar-sign.svg?color=%23059669" width="20" height="20" align="absmiddle" alt="" />
        &nbsp;Amount-Conditional Decisions <code>&tau;(a)</code>
      </h3>
      <p>
        Replaces uniform probability cutoffs with amount-conditional decision layers and quartile-shrunk multiplicative Bayes rules that directly maximize expected economic net benefit under both fixed and tiered false-alert costs <i>c</i><sub>FP</sub>(<i>a</i>) = <i>c</i><sub>0</sub> + &alpha;<i>a</i>.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>
        <img src="https://api.iconify.design/lucide/sliders-horizontal.svg?color=%232563EB" width="20" height="20" align="absmiddle" alt="" />
        &nbsp;Exact <code>O(n)</code> Venn-Abers Calibration
      </h3>
      <p>
        Implements linear-time inductive Venn-Abers probability calibration via forward/reverse PAVA sweeps in <code>core.py</code>, producing well-calibrated multi-probabilistic fraud estimates without parametric distribution assumptions.
      </p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>
        <img src="https://api.iconify.design/lucide/cpu.svg?color=%237C3AED" width="20" height="20" align="absmiddle" alt="" />
        &nbsp;Evidence-Weighted Rule Ensemble
      </h3>
      <p>
        Combines <strong>9 diverse scorer streams</strong> across calibrated and amount-conditional layers using expanding-window chronological OOF evidence, forward-chained validation, precision-weighted top-K ranking, optimism-corrected voting, and causal drift monitoring.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>
        <img src="https://api.iconify.design/lucide/shield-alert.svg?color=%23DC2626" width="20" height="20" align="absmiddle" alt="" />
        &nbsp;Leak-Free Rolling-Origin Protocol
      </h3>
      <p>
        Enforces strictly chronological, non-overlapping rolling-origin splits with split-isolated ordinal encoding (fitted exclusively on <code>Xtr</code>) and benchmarks ACE against <strong>21 comparison arms</strong> (<code>B1</code>, <code>CBDS</code>, <code>B01–B10</code>, <code>I2–I10</code>).
      </p>
    </td>
  </tr>
</table>

<br />

## <img src="https://api.iconify.design/lucide/git-branch.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="ACE Decision Engine Architecture" width="100%" />
</p>

<details>
<summary>
  <img src="https://api.iconify.design/lucide/code-2.svg?color=%234B5563" width="16" height="16" align="absmiddle" alt="" />
  <b> Mermaid Source</b>
</summary>
<br />

```mermaid
flowchart LR
    A["6 Public Corpora<br/>(ULB · IEEE · Sparkov · PaySim · BankSim · CTMF)"] --> B["Chronological<br/>Rolling-Origin Splits"]
    B --> C["Split-Isolated<br/>Ordinal Encoding"]
    C --> D["9 Scorer Streams<br/>(lgbm · costwt · xgb · csxgb · ens2 · ens3 · ens4 · stack · twostage)"]
    D --> E["Exact O(n)<br/>Venn-Abers Calibration"]
    E --> F["Amount-Conditional<br/>Decision Layers τ(a)"]
    F --> G["Evidence-Weighted Voting<br/>& Causal Drift Monitor"]
    G --> H["Economic Net Benefit<br/>& Headline Metrics"]
```

</details>

<br />

## <img src="https://api.iconify.design/lucide/folder-tree.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> Repository Structure

<table>
  <thead>
    <tr>
      <th align="left">File</th>
      <th align="left">Role</th>
      <th align="left">Core Components</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>core.py</code></td>
      <td><strong>Engine Primitives</strong></td>
      <td>Leak-free loaders for all 6 corpora, rolling-origin splitter, split-isolated encoders, scorer implementations, exact <i>O</i>(<i>n</i>) inductive Venn-Abers calibration, <code>TauA</code> amount-conditional thresholds, and evaluation metrics.</td>
    </tr>
    <tr>
      <td><code>run.py</code></td>
      <td><strong>Benchmark Runner</strong></td>
      <td>Full ACE decision engine (9 scorer streams &times; calibrated &amp; amount-conditional layers, expanding OOF evidence, forward-chained validation, precision-weighted ranking, optimism-corrected voting, causal drift monitor) and all 21 comparison arms.</td>
    </tr>
    <tr>
      <td><code>cost_sensitivity.py</code></td>
      <td><strong>Cost-Sensitivity Suite</strong></td>
      <td>Companion script for currency-scaled <i>c</i><sub>FP</sub> sweeps (e.g., PaySim across {5, 500, 5000, 50000}) and tiered investigation costs <i>c</i><sub>FP</sub>(<i>a</i>) = <i>c</i><sub>0</sub> + &alpha;<i>a</i>, plus a self-contained synthetic smoke test.</td>
    </tr>
    <tr>
      <td><code>assets/architecture.svg</code></td>
      <td><strong>Architecture Diagram</strong></td>
      <td>Vector flowchart of the end-to-end ACE pipeline rendered from the Mermaid specification.</td>
    </tr>
    <tr>
      <td><code>requirements.txt</code></td>
      <td><strong>Dependencies</strong></td>
      <td>Pinned minimum versions for NumPy, pandas, scikit-learn, SciPy, LightGBM, XGBoost, imbalanced-learn, PyTorch, and Matplotlib.</td>
    </tr>
    <tr>
      <td><code>LICENSE</code></td>
      <td><strong>License</strong></td>
      <td>Permissive MIT License.</td>
    </tr>
  </tbody>
</table>

<br />

## <img src="https://api.iconify.design/lucide/database.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> Public Benchmark Corpora

All six benchmark datasets are publicly hosted on Kaggle. Pass the corresponding <code>--dataset</code> key to <code>run.py</code> or <code>cost_sensitivity.py</code>:

<table>
  <thead>
    <tr>
      <th align="center">#</th>
      <th align="left">Corpus</th>
      <th align="center">CLI Key</th>
      <th align="left">Split-Isolated Categorical Columns</th>
      <th align="center">Source</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">1</td>
      <td><strong>ULB Credit Card Fraud</strong></td>
      <td align="center"><code>ulb</code></td>
      <td><em>Numeric PCA features only</em></td>
      <td align="center"><a href="https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="ULB" /></a></td>
    </tr>
    <tr>
      <td align="center">2</td>
      <td><strong>IEEE-CIS Fraud Detection</strong></td>
      <td align="center"><code>ieee</code></td>
      <td><em>Numeric float32 features</em></td>
      <td align="center"><a href="https://www.kaggle.com/c/ieee-fraud-detection"><img src="https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="IEEE-CIS" /></a></td>
    </tr>
    <tr>
      <td align="center">3</td>
      <td><strong>Sparkov Simulated Fraud</strong></td>
      <td align="center"><code>sparkov</code></td>
      <td><code>category</code>, <code>gender</code>, <code>state</code>, <code>job</code>, <code>merchant</code>, <code>city</code></td>
      <td align="center"><a href="https://www.kaggle.com/datasets/kartik2112/fraud-detection"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Sparkov" /></a></td>
    </tr>
    <tr>
      <td align="center">4</td>
      <td><strong>PaySim Mobile Money</strong></td>
      <td align="center"><code>paysim</code></td>
      <td><code>type</code></td>
      <td align="center"><a href="https://www.kaggle.com/datasets/ealaxi/paysim1"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="PaySim" /></a></td>
    </tr>
    <tr>
      <td align="center">5</td>
      <td><strong>BankSim Payments</strong></td>
      <td align="center"><code>banksim</code></td>
      <td><code>gender</code>, <code>zipcodeOri</code>, <code>category</code></td>
      <td align="center"><a href="https://www.kaggle.com/datasets/ealaxi/banksim1"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="BankSim" /></a></td>
    </tr>
    <tr>
      <td align="center">6</td>
      <td><strong>CaixaBank (CTMF)</strong></td>
      <td align="center"><code>ctmf</code></td>
      <td><code>use_chip</code>, <code>merchant_city</code>, <code>merchant_state</code>, <code>errors</code></td>
      <td align="center"><a href="https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="CaixaBank" /></a></td>
    </tr>
  </tbody>
</table>

<details>
<summary>
  <img src="https://api.iconify.design/lucide/folder-open.svg?color=%234B5563" width="16" height="16" align="absmiddle" alt="" />
  <b> Local Data Directory Layout (Windows &amp; Kaggle)</b>
</summary>
<br />
<p>
  Loaders in <code>core.py</code> search <code>/kaggle/input</code> first and automatically fall back to local Windows paths under <code>C:\Users\Javad\my-project\data\</code>:
</p>

```text
C:\Users\Javad\my-project\data\
├── creditcard.csv                        # ulb (searched recursively)
├── paysim\**\*.csv                       # paysim
├── banksim\**\*.csv                      # banksim
└── ctmf\
    ├── **\transactions_data.csv          # ctmf transactions
    └── **\train_fraud_labels.json        # ctmf labels
```
</details>

<br />

## <img src="https://api.iconify.design/lucide/play.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Installation (Zero-Data Smoke Test)

Run the self-contained synthetic smoke test to verify your environment end-to-end without downloading external datasets:

```bash
python cost_sensitivity.py --smoke_test
```

### 3. Run the Primary ACE Benchmark

```bash
# Full 3-origin rolling evaluation on ULB
python run.py --dataset ulb --out results/ulb

# Fast verification pass (--quick)
python run.py --dataset ulb --out results/ulb_quick --quick
```

### 4. Run the Companion Cost-Sensitivity Sweep

```bash
# Currency-scaled false-alert cost sweep on PaySim
python cost_sensitivity.py --dataset paysim --c_fp_list 5 500 5000 50000 --origin 1 --seed 2026

# Tiered investigation cost sweep: c_FP(a) = c0 + alpha * a
python cost_sensitivity.py --dataset ulb --c_fp_list 5 10 25 --alpha 0.01 --origin 1 --seed 2026
```

<br />

## <img src="https://api.iconify.design/lucide/terminal.svg?color=%232563EB" width="22" height="22" align="absmiddle" alt="" /> CLI Reference

<details open>
<summary>
  <img src="https://api.iconify.design/lucide/file-code-2.svg?color=%234B5563" width="16" height="16" align="absmiddle" alt="" />
  <b> <code>run.py</code> — Primary Benchmark Arguments</b>
</summary>
<br />
<table>
  <thead>
    <tr>
      <th align="left">Flag</th>
      <th align="left">Type / Choices</th>
      <th align="center">Default</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>--dataset</code></td>
      <td><code>ulb</code>, <code>ieee</code>, <code>sparkov</code>, <code>paysim</code>, <code>banksim</code>, <code>ctmf</code></td>
      <td align="center"><em>required</em></td>
      <td>Target fraud corpus to evaluate.</td>
    </tr>
    <tr>
      <td><code>--out</code></td>
      <td><code>str</code></td>
      <td align="center"><code>"."</code></td>
      <td>Output directory for per-cell results and <code>headline_&lt;dataset&gt;.csv</code>.</td>
    </tr>
    <tr>
      <td><code>--origins</code></td>
      <td><code>int</code></td>
      <td align="center"><code>3</code></td>
      <td>Number of chronological rolling origins to evaluate.</td>
    </tr>
    <tr>
      <td><code>--origins-offset</code></td>
      <td><code>int</code></td>
      <td align="center"><code>0</code></td>
      <td>Skip the first <em>k</em> origins (useful for resuming interrupted runs).</td>
    </tr>
    <tr>
      <td><code>--origins-cap</code></td>
      <td><code>int</code></td>
      <td align="center"><code>0</code></td>
      <td>Stop before this origin index (<code>0</code> = no cap).</td>
    </tr>
    <tr>
      <td><code>--quick</code></td>
      <td><code>flag</code></td>
      <td align="center"><code>False</code></td>
      <td>Enable quick execution mode for fast diagnostics.</td>
    </tr>
  </tbody>
</table>
</details>

<details>
<summary>
  <img src="https://api.iconify.design/lucide/sliders.svg?color=%234B5563" width="16" height="16" align="absmiddle" alt="" />
  <b> <code>cost_sensitivity.py</code> — Cost-Sensitivity Arguments</b>
</summary>
<br />
<table>
  <thead>
    <tr>
      <th align="left">Flag</th>
      <th align="left">Type / Choices</th>
      <th align="center">Default</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>--dataset</code></td>
      <td><code>ulb</code>, <code>ieee</code>, <code>sparkov</code>, <code>paysim</code>, <code>banksim</code>, <code>ctmf</code></td>
      <td align="center"><code>paysim</code></td>
      <td>Corpus for cost-sensitivity evaluation.</td>
    </tr>
    <tr>
      <td><code>--c_fp_list</code></td>
      <td><code>float+</code></td>
      <td align="center"><code>5 500 5000 50000</code></td>
      <td>One or more false-positive investigation cost points (<i>c</i><sub>0</sub>).</td>
    </tr>
    <tr>
      <td><code>--alpha</code></td>
      <td><code>float</code></td>
      <td align="center"><code>0.0</code></td>
      <td>Proportional cost slope &alpha; in tiered cost <i>c</i><sub>FP</sub>(<i>a</i>) = <i>c</i><sub>0</sub> + &alpha;<i>a</i>.</td>
    </tr>
    <tr>
      <td><code>--origin</code></td>
      <td><code>0</code>, <code>1</code>, <code>2</code></td>
      <td align="center"><code>1</code></td>
      <td>Rolling origin index to evaluate.</td>
    </tr>
    <tr>
      <td><code>--seed</code></td>
      <td><code>int</code></td>
      <td align="center"><code>2026</code></td>
      <td>Random seed for deterministic runs.</td>
    </tr>
    <tr>
      <td><code>--data_root</code></td>
      <td><code>str</code></td>
      <td align="center"><code>/kaggle/input</code></td>
      <td>Primary data root directory before local fallback.</td>
    </tr>
    <tr>
      <td><code>--out_dir</code></td>
      <td><code>str</code></td>
      <td align="center"><code>cost_sensitivity_out</code></td>
      <td>Directory where sweep outputs are written.</td>
    </tr>
    <tr>
      <td><code>--smoke_test</code></td>
      <td><code>flag</code></td>
      <td align="center"><code>False</code></td>
      <td>Run self-contained synthetic skewed-amount smoke test.</td>
    </tr>
  </tbody>
</table>
</details>

<details>
<summary>
  <img src="https://api.iconify.design/lucide/bar-chart-3.svg?color=%234B5563" width="16" height="16" align="absmiddle" alt="" />
  <b> Output Headline Metrics (<code>headline_&lt;dataset&gt;.csv</code>)</b>
</summary>
<br />
<table>
  <thead>
    <tr>
      <th align="left">Column</th>
      <th align="left">Metric</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>nb</code></td><td>Mean Economic Net Benefit per transaction</td></tr>
    <tr><td><code>dr1</code></td><td>Detection Rate at 1% False Positive Rate</td></tr>
    <tr><td><code>f1</code></td><td>F1 Score of deployed alert decisions</td></tr>
    <tr><td><code>prauc</code></td><td>Area Under the Precision–Recall Curve (PR-AUC)</td></tr>
    <tr><td><code>auc</code></td><td>Area Under the ROC Curve (ROC-AUC)</td></tr>
    <tr><td><code>miss</code></td><td>Missed Fraud Value Rate</td></tr>
    <tr><td><code>alerts</code></td><td>Alert Volume / Rate</td></tr>
  </tbody>
</table>
</details>

<br />

<div align="center">
  <hr />
  <p>
    Released under the <a href="LICENSE"><strong>MIT License</strong></a> &nbsp;&bull;&nbsp;
    Copyright &copy; 2026 <a href="https://github.com/JavadKhiabani-Dev">Javad Khiabani</a> &amp; Toktam Ghafarian Mabhoot
  </p>
</div>
