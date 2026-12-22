<div align="center">

# SpecGround

### Agentic Visual Grounding via Dual-Graph Reasoning and Spectral Candidate Modeling

<p>
  Chujie Wang<sup>1,*</sup>, Can Ran<sup>1,*</sup>, Ruiqi Liu<sup>2</sup>, Yuxiang Ruan<sup>1</sup>, Yuhao Pan<sup>3</sup>,<br/>
  Longjun Lu<sup>1</sup>, Chenfei Wu<sup>1</sup>, Xi Chen<sup>1,&dagger;</sup>, Chu He<sup>1,&dagger;</sup>
</p>

<p>
  <sup>1</sup>Wuhan University &nbsp;&middot;&nbsp;
  <sup>2</sup>University of Toronto &nbsp;&middot;&nbsp;
  <sup>3</sup>The Hong Kong University of Science and Technology
</p>

<p>
  <a href="https://chujie-wang.github.io/SpecGround/">
    <img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square&logo=githubpages&logoColor=white" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2612.33199">
    <img src="https://img.shields.io/badge/arXiv-2612.33199-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p>
  <a href="#english"><b>English</b></a> &nbsp;|&nbsp; <a href="#简体中文"><b>简体中文</b></a>
</p>

<br/>

<img src="assets/framework.jpg" width="96%" alt="SpecGround Framework Overview"/>

</div>

---

<a id="english"></a>

## 📌 Overview

SpecGround is a training-free referring expression comprehension (REC) framework that formulates visual grounding as a bounded sequence of state transitions over frozen open-vocabulary detectors (`Rex-Omni`, `GroundingDINO-T`, and `YOLO-World`) and a frozen language controller (`Qwen3.6-35B-A3B`). It maintains a directed scene-relation graph, a symmetric candidate-affinity graph, and a normalized Laplacian spectral representation for ambiguity-aware candidate verification and recovery.

## 📊 Main Results

Top-1 Acc@0.5 (%) on the RefCOCO, RefCOCO+, and RefCOCOg benchmarks (57,457 expressions):

| Method | RC val | RC testA | RC testB | RC+ val | RC+ testA | RC+ testB | RCg val | RCg test | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rex-Omni | 87.69 | 89.48 | 83.83 | 80.37 | 85.12 | 72.94 | 83.66 | 84.07 | 83.40 |
| **SpecGround (Rex)** | **89.07** | **89.94** | **84.34** | **80.96** | **85.96** | **73.25** | **85.80** | **86.04** | **84.42** |
| GroundingDINO-T | 50.45 | 56.92 | 45.02 | 51.32 | 56.79 | 46.14 | 60.56 | 59.74 | 53.37 |
| **SpecGround (DINO-T)** | **67.13** | **70.81** | **61.73** | **58.63** | **64.06** | **53.65** | **69.36** | **69.41** | **64.35** |
| YOLO-World | 38.74 | 45.40 | 33.50 | 38.12 | 42.77 | 34.34 | 45.77 | 46.90 | 40.69 |
| **SpecGround (YOLO)** | **60.93** | **68.53** | **52.52** | **53.44** | **59.71** | **45.76** | **61.29** | **61.00** | **57.90** |

<div align="center">
  <img src="assets/demo_refcoco_corrections.jpg" width="96%" alt="Qualitative Corrections on RefCOCO Family"/>
</div>

## 📁 Repository Structure

```text
SpecGround/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── launch_vllm_qwen36_35b.sh
│   ├── run_refcoco_rex.sh
│   ├── run_refcoco_detectors.sh
│   ├── evaluate_refcoco_rex_baseline.py
│   ├── evaluate_rex_recovery_upper_bound.py
│   ├── evaluate_refcoco_detector_baseline.py
│   ├── specground_qwen_candidate_verifier.py
│   ├── compare_specground_to_baseline.py
│   ├── summarize_refcoco_family_matrix.py
│   ├── evaluate_refcoco.py
│   └── _bootstrap.py
├── src/specground/
│   ├── config.py
│   ├── data/
│   ├── evaluation/
│   ├── graph/
│   ├── perception/
│   ├── query/
│   └── schemas/
├── pyproject.toml
└── requirements.txt
```

## ⚙️ Installation

1. Install dependencies and package:

```bash
pip install -r requirements.txt
pip install -e .
```

2. Install the controller runtime and perception backends from their official repositories:
   - **Controller**: `Qwen/Qwen3.6-35B-A3B` served via `vLLM` (OpenAI-compatible API).
   - **Rex-Omni**: official `IDEA-Research/Rex-Omni` package and checkpoint.
   - **GroundingDINO-T**: official `GroundingDINO` (`GroundingDINO_SwinT_OGC.py`, `groundingdino_swint_ogc.pth`).
   - **YOLO-World**: official `YOLO-World` (`yolo_world_v2_s` config and checkpoint, plus `mmdet`/`mmengine`).

If your detector environment and `vLLM` environment use separate Python/CUDA installations, pass them via `DETECTOR_PYTHON` and `SPEC_PYTHON` in `scripts/run_refcoco_detectors.sh`.

## 🗂️ Data Preparation

Download RefCOCO (UNC), RefCOCO+ (UNC), RefCOCOg (UMD), and COCO `train2014` images, then configure the paths in `configs/default.yaml`:

```yaml
paths:
  refcoco_root: ./data/refcoco
  coco_images_root: null
```

## 🚀 Usage

### 1. Start the Qwen3.6-35B-A3B Controller

```bash
MODEL_DIR=/path/to/Qwen3.6-35B-A3B bash scripts/launch_vllm_qwen36_35b.sh
```

### 2. Run SpecGround with Rex-Omni

```bash
REX_OMNI_MODEL_PATH=/path/to/Rex-Omni bash scripts/run_refcoco_rex.sh
```

### 3. Run SpecGround with GroundingDINO-T

```bash
BRANCH=groundingdino_t \
  DETECTOR_PYTHON=/path/to/detector-env/bin/python \
  SPEC_PYTHON=/path/to/specground-env/bin/python \
  DETECTOR_MODEL=/path/to/groundingdino_swint_ogc.pth \
  DETECTOR_CONFIG=/path/to/GroundingDINO_SwinT_OGC.py \
  bash scripts/run_refcoco_detectors.sh
```

### 4. Run SpecGround with YOLO-World

```bash
BRANCH=yoloworld_v2s \
  DETECTOR_PYTHON=/path/to/detector-env/bin/python \
  SPEC_PYTHON=/path/to/specground-env/bin/python \
  DETECTOR_MODEL=/path/to/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth \
  DETECTOR_CONFIG=/path/to/yolo_world_v2_s_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py \
  bash scripts/run_refcoco_detectors.sh
```

### 5. Summarize Evaluation Results

```bash
python3 scripts/summarize_refcoco_family_matrix.py
```

The aggregated outputs are saved to `outputs/runs/refcoco_matrix/matrix_summary.csv` and `outputs/runs/refcoco_matrix/matrix_summary.json`.

<a id="citation"></a>

## 📝 Citation

```bibtex
@misc{wang2026specgroundagenticvisualgrounding,
      title={SpecGround: Agentic Visual Grounding via Dual-Graph Reasoning and Spectral Candidate Modeling},
      author={Chujie Wang and Can Ran and Ruiqi Liu and Yuxiang Ruan and Yuhao Pan and Longjun Lu and Chenfei Wu and Xi Chen and Chu He},
      year={2026},
      eprint={2612.33199},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.33199},
}
```

---

<a id="简体中文"></a>

## 📌 简介

SpecGround 是一个免训练的指代表达定位（REC）框架。基于冻结的开放词表检测器（`Rex-Omni`、`GroundingDINO-T`、`YOLO-World`）与冻结的语言控制器（`Qwen3.6-35B-A3B`），SpecGround 将视觉定位建模为受约束的多步状态转移过程，显式维护有向场景关系图、对称候选亲和图与对称归一化拉普拉斯谱嵌入，实现歧义感知的候选验证与目标恢复。

## 📊 主要实验结果

在 RefCOCO、RefCOCO+ 与 RefCOCOg 全量 8 个划分（共 57,457 条指代表达）上的 Top-1 Acc@0.5（%）：

| 方法 | RC val | RC testA | RC testB | RC+ val | RC+ testA | RC+ testB | RCg val | RCg test | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rex-Omni | 87.69 | 89.48 | 83.83 | 80.37 | 85.12 | 72.94 | 83.66 | 84.07 | 83.40 |
| **SpecGround (Rex)** | **89.07** | **89.94** | **84.34** | **80.96** | **85.96** | **73.25** | **85.80** | **86.04** | **84.42** |
| GroundingDINO-T | 50.45 | 56.92 | 45.02 | 51.32 | 56.79 | 46.14 | 60.56 | 59.74 | 53.37 |
| **SpecGround (DINO-T)** | **67.13** | **70.81** | **61.73** | **58.63** | **64.06** | **53.65** | **69.36** | **69.41** | **64.35** |
| YOLO-World | 38.74 | 45.40 | 33.50 | 38.12 | 42.77 | 34.34 | 45.77 | 46.90 | 40.69 |
| **SpecGround (YOLO)** | **60.93** | **68.53** | **52.52** | **53.44** | **59.71** | **45.76** | **61.29** | **61.00** | **57.90** |

## 📁 目录结构

```text
SpecGround/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── launch_vllm_qwen36_35b.sh
│   ├── run_refcoco_rex.sh
│   ├── run_refcoco_detectors.sh
│   ├── evaluate_refcoco_rex_baseline.py
│   ├── evaluate_rex_recovery_upper_bound.py
│   ├── evaluate_refcoco_detector_baseline.py
│   ├── specground_qwen_candidate_verifier.py
│   ├── compare_specground_to_baseline.py
│   ├── summarize_refcoco_family_matrix.py
│   ├── evaluate_refcoco.py
│   └── _bootstrap.py
├── src/specground/
│   ├── config.py
│   ├── data/
│   ├── evaluation/
│   ├── graph/
│   ├── perception/
│   ├── query/
│   └── schemas/
├── pyproject.toml
└── requirements.txt
```

## ⚙️ 环境安装

1. 安装依赖与本包：

```bash
pip install -r requirements.txt
pip install -e .
```

2. 按各官方仓库说明安装控制器与感知底座依赖并准备对应权重：
   - **控制器**：通过 `vLLM` 部署 `Qwen/Qwen3.6-35B-A3B`（OpenAI 兼容接口）。
   - **Rex-Omni**：官方 `IDEA-Research/Rex-Omni` 代码包与权重。
   - **GroundingDINO-T**：官方 `GroundingDINO`（`GroundingDINO_SwinT_OGC.py` 与 `groundingdino_swint_ogc.pth`）。
   - **YOLO-World**：官方 `YOLO-World`（`yolo_world_v2_s` 配置文件与权重，以及 `mmdet`/`mmengine`）。

若检测器环境与 `vLLM` 环境使用独立的 Python/CUDA，可在 `scripts/run_refcoco_detectors.sh` 中分别通过 `DETECTOR_PYTHON` 与 `SPEC_PYTHON` 指定。

## 🗂️ 数据准备

下载 RefCOCO（UNC）、RefCOCO+（UNC）、RefCOCOg（UMD）标注及 COCO `train2014` 图像，并在 `configs/default.yaml` 中配置本地路径：

```yaml
paths:
  refcoco_root: ./data/refcoco
  coco_images_root: null
```

## 🚀 运行方式

### 1. 启动 Qwen3.6-35B-A3B 控制器服务

```bash
MODEL_DIR=/path/to/Qwen3.6-35B-A3B bash scripts/launch_vllm_qwen36_35b.sh
```

### 2. 运行 Rex-Omni + SpecGround

```bash
REX_OMNI_MODEL_PATH=/path/to/Rex-Omni bash scripts/run_refcoco_rex.sh
```

### 3. 运行 GroundingDINO-T + SpecGround

```bash
BRANCH=groundingdino_t \
  DETECTOR_PYTHON=/path/to/detector-env/bin/python \
  SPEC_PYTHON=/path/to/specground-env/bin/python \
  DETECTOR_MODEL=/path/to/groundingdino_swint_ogc.pth \
  DETECTOR_CONFIG=/path/to/GroundingDINO_SwinT_OGC.py \
  bash scripts/run_refcoco_detectors.sh
```

### 4. 运行 YOLO-World + SpecGround

```bash
BRANCH=yoloworld_v2s \
  DETECTOR_PYTHON=/path/to/detector-env/bin/python \
  SPEC_PYTHON=/path/to/specground-env/bin/python \
  DETECTOR_MODEL=/path/to/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth \
  DETECTOR_CONFIG=/path/to/yolo_world_v2_s_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py \
  bash scripts/run_refcoco_detectors.sh
```

### 5. 汇总评测结果

```bash
python3 scripts/summarize_refcoco_family_matrix.py
```

汇总结果保存在 `outputs/runs/refcoco_matrix/matrix_summary.csv` 与 `outputs/runs/refcoco_matrix/matrix_summary.json`。
