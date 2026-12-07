# Licensing, Attribution & Dataset References

TerraWatch combines original engineering code (MIT licensed) with established remote-sensing benchmarks, open-weight neural backbones, and vision-language models. Every upstream dataset, model architecture, and checkpoint used in TerraWatch is tracked by cryptographic revision or SHA-256 digest and governed by its respective license terms.

---

## 1. TerraWatch Source Code License

All original source code, FastAPI backend services, geospatial workbench UI assets, evaluation harnesses, fused Triton kernels, deployment manifests, and documentation created by **IIT Madras BS DSAI Lab Group 7** (`Priyanshu Agarwal`, `Sarthak Saini`, `Sujal Raj Pradhan`, `Shoaib Sadiq Salehmohamed`) are released under the **MIT License**.

See the root [`LICENSE`](../LICENSE) file for the complete license text.

---

## 2. Dataset Licenses & Provenance

Raw satellite imagery archives are **never committed to Git**. Datasets are acquired directly from their canonical upstream hosts and validated via SHA-256 / MD5 checksums recorded in [`configs/datasets.yaml`](../configs/datasets.yaml).

| Dataset | Canonical Source & Pinned Revision | License / Governance Terms | Role in TerraWatch |
|---|---|---|---|
| **LEVIR-MCI** (and LEVIR-CC) | [Hugging Face `lcybuaa/LEVIR-MCI`](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI) (`dff09c709999b5b1f1f1806024811c65a6b14dfe`) | Research-only academic use; retain original author attribution; no redistribution of raw archives in Git | Primary governed training (`6,444`), validation (`1,242`), and held-out test (`1,858`) benchmark for road/building detection, captioning, and claim verification |
| **SECOND-CC-AUG** | [Zenodo Record `16937571`](https://doi.org/10.5281/zenodo.16937571) (`md5:ca930ddb819d68a797938b940d1711f1`) | **CC BY 4.0** (author Zenodo release); retain upstream SECOND imagery attribution | Zero-shot cross-dataset transfer benchmark (`530` Val + `1,142` Test pairs; 6 semantic land-cover classes; strictly held out from training) |
| **LEVIR-CD / LEVIR-CD+ / S2Looking / SYSU-CD** | Catalogued in [`configs/datasets.yaml`](../configs/datasets.yaml) | Research-only academic use; retain attribution | Referenced in multi-source data governance inventory and future multi-region roadmap |
| **ChangeChat-105k** | [Hugging Face `hlwu/changechat-105k`](https://huggingface.co/datasets/hlwu/changechat-105k) (`2e467fccf34d24dfebff544858145ecb4c809acd`) | **CC BY 4.0** (annotations; underlying image terms separate) | Catalogued for future instruction-tuned remote-sensing extensions |
| **WHU-CDC** | [Hugging Face `hygge10111/RS-CDC`](https://huggingface.co/datasets/hygge10111/RS-CDC) | No verified derivative caption license | **Explicitly excluded from training** under TerraWatch's data governance contract (`training_eligible: false`) |

---

## 3. Upstream Model & Library Licenses

| Component | Upstream Repository / Model | Pinned Commit / Revision | License | Usage in TerraWatch |
|---|---|---|---|---|
| **BIT-CD** (Bitemporal Image Transformer) | [`justchenhao/BIT_CD`](https://github.com/justchenhao/BIT_CD) | `adcd7aea6f23` | MIT / Academic Research | Stage A Change Detector architecture (`D03_bit_lr3e4`, ResNet-18 backbone) |
| **ChangeFormer** | [`wgcban/ChangeFormer`](https://github.com/wgcban/ChangeFormer) | `afd1b7ed640a` | Apache-2.0 / Academic Research | Controlled Transformer detector baseline (`A04_changeformer`) |
| **RSCaMa** | [`Chen-Yang-Liu/RSCaMa`](https://github.com/Chen-Yang-Liu/RSCaMa) & [`lcybuaa/RSCaMa`](https://huggingface.co/lcybuaa/RSCaMa) | `aa68e4c6933c` / HF `3e527e6656b6` | Apache-2.0 / Research | Stage B Change Captioner architecture (`C06_rscama_frozen_clip`) and external reference (`C00`) |
| **OpenAI CLIP (ViT-B/32)** | [`openai/CLIP`](https://github.com/openai/CLIP) | `dcba3cb2e282` | MIT License | Frozen visual encoder backbone inside Stage B RSCaMa |
| **Qwen3-VL-4B-Instruct** | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 | Stage D frozen selective visual referee (invoked on `9.73%` of ambiguous claims) |
| **PyTorch / TorchVision / Triton** | PyTorch Foundation / OpenAI | `torch >= 2.8`, `triton >= 3.6` | BSD-3-Clause / MIT | Deep learning runtime and exact fused selective-scan GPU kernel |
| **OpenCV / FastAPI / Uvicorn** | OpenCV / Tiangolo / Encode | `opencv-python-headless`, `fastapi`, `uvicorn` | Apache-2.0 / MIT / BSD-3-Clause | Stage C deterministic structural witness and production REST API server |
| **Hugging Face Transformers** | Hugging Face | `4.39.3` (captioner), `>= 4.57` / `5.x` (referee) | Apache-2.0 | Mamba state-space blocks, CLIP wrappers, and Qwen3-VL inference |

---

## 4. Academic References (BibTeX)

If you use TerraWatch, its evaluation suite, or its underlying datasets and architectures in academic work, please cite the relevant upstream publications alongside the TerraWatch project:

```bibtex
@misc{terrawatch2026,
  title        = {TerraWatch: Evidence-Grounded Satellite Image Change Detection, Captioning, and Calibrated Hybrid Verification},
  author       = {Agarwal, Priyanshu and Saini, Sarthak and Pradhan, Sujal Raj and Salehmohamed, Shoaib Sadiq},
  year         = {2026},
  howpublished = {IIT Madras BS Data Science and AI Lab (BSDA4001), Group 7 Capstone Project},
  url          = {https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project}
}

@article{chen2022bit,
  title   = {Remote Sensing Image Change Detection With Transformers},
  author  = {Chen, Hao and Qi, Zipeng and Shi, Zhenwei},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {60},
  pages   = {1--14},
  year    = {2022},
  doi     = {10.1109/TGRS.2021.3095166}
}

@article{liu2024rscama,
  title   = {RSCaMa: Remote Sensing Image Change Captioning With State Space Model},
  author  = {Liu, Chenyang and Chen, Keyan and Chen, Biao and Zhang, Haotian and Zou, Zhengxia and Shi, Zhenwei},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  volume  = {21},
  pages   = {1--5},
  year    = {2024},
  doi     = {10.1109/LGRS.2024.3422460}
}

@article{liu2024levirmci,
  title   = {Change-Agent: Toward Interactive Comprehensive Remote Sensing Change Interpretation and Analysis},
  author  = {Liu, Chenyang and Chen, Keyan and Zhang, Haotian and Qi, Zipeng and Zou, Zhengxia and Shi, Zhenwei},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {62},
  pages   = {1--16},
  year    = {2024},
  doi     = {10.1109/TGRS.2024.3425815}
}

@inproceedings{bandara2022changeformer,
  title     = {A Transformer-Based Siamese Network for Change Detection},
  author    = {Bandara, Wele Gedara Chaminda and Patel, Vishal M.},
  booktitle = {IEEE International Geoscience and Remote Sensing Symposium (IGARSS)},
  pages     = {207--210},
  year      = {2022}
}

@article{yang2022second,
  title   = {Asymmetric Siamese Networks for Semantic Change Detection in Aerial Images},
  author  = {Yang, Kunping and Xia, Gui-Song and Liu, Zicheng and Du, Bo and Yang, Wen and Pelillo, Marcello and Zhang, Liangpei},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {60},
  pages   = {1--18},
  year    = {2022}
}

@inproceedings{radford2021clip,
  title     = {Learning Transferable Visual Models From Natural Language Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle = {International Conference on Machine Learning (ICML)},
  pages     = {8748--8763},
  year      = {2021}
}

@misc{qwen3vl2025,
  title  = {Qwen3-VL Technical Report},
  author = {Qwen Team, Alibaba Group},
  year   = {2025},
  url    = {https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct}
}
```
