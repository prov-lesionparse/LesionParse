# LesionParse: Learning 3D Lesion Segmentation from Masks and Routine Radiology Reports through Visual Understanding

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.19815-B31B1B.svg)](https://arxiv.org/abs/2612.19815)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-LesionParse-yellow)](https://huggingface.co/prov-lesionparse/LesionParse)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

<p align="center">
  <img src="documentation/assets/LesionParseLogo.png" alt="LesionParse logo" width="60%"/>
</p>

LesionParse is a **3D vision-language model for semantic lesion segmentation in CT**. Ask for a type of finding, an organ or the whole scan, and it **answers in text and returns one mask with all matching lesions**. It learns from **voxel masks and routine radiology reports** together, so it learns what a lesion is alongside where it is. This repository contains the official inference code of our paper.

> **Authors**: Maximilian Rokuss, Jeya Maria Jose Valanarasu, Naoto Usuyama, Juan Manuel Zambrano Chaves, Theodore Zhengde Zhao, Reuben Tan, Cliff Wong, Jaspreet Bagga, Guanghui Qin, Sheng Zhang, Wen-wai Yim, Sam Preston, Alejandro Lozano, Yannick Kirchhoff, Carlo Bifulco, Rom Leidner, Mu Wei, Jianfeng Gao, Klaus Maier-Hein, Tristan Naumann, Hoifung Poon  
> **Paper**: [![arXiv](https://img.shields.io/badge/arXiv-2612.19815-B31B1B.svg)](https://arxiv.org/abs/2612.19815)

---

## Overview

Segmentation and report understanding are both posed as **question answering**. A question gate focuses the 3D image features on the regions the question is about, and the mask is decoded from these same features. Report answers therefore train the features that masks are decoded from. The model builds on [VoxTell](https://github.com/MIC-DKFZ/VoxTell).

<img src="documentation/assets/LesionParseOverview.png" alt="LesionParse overview"/>

- **Trained on masks and reports**: 21.7K annotated CT volumes and 315K CT-report pairs from 70K cancer patients.
- **State of the art on seven held-out CT cohorts**: +9.8 mean Dice and +8.8 lesion-wise F1 over the previous best model.
- **Knows what it segments**: asked separately for primary tumors, lymph nodes and metastases in the same scan, it nearly doubles the strongest prior model.

---

## 🛠 Installation

```bash
pip install git+https://github.com/prov-lesionparse/LesionParse.git
```

LesionParse needs Python 3.10+ and an NVIDIA GPU with 16 GB of memory, or 12 GB with `--low-memory`. If pip installs a PyTorch build that does not match your driver, install [PyTorch](https://pytorch.org/get-started/locally/) first.

---

## 🚀 Getting Started

```bash
lesionparse-predict -i ct.nii.gz -o output/ -p "liver lesion" "kidney"
```

This writes one mask per prompt (`ct_liver_lesion.nii.gz`, `ct_kidney.nii.gz`) and `ct_answers.json` with the text answers of the model. The weights are downloaded on first use.

| Option | Description |
|---|---|
| `-i` | CT scan (`.nii` or `.nii.gz`) |
| `-o` | Output folder |
| `-p` | One or more prompts, each a finding or an organ |
| `-m` | Local folder with the weights, instead of the download |
| `--show-requests` | Print the request for every prompt and exit |
| `--free-text` | Send the prompts to the model as typed |
| `--low-memory` | For GPUs with 12 GB |
| `--device` | Default `cuda` |

The same from Python:

```python
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from lesionparse.inference.predictor import LesionParsePredictor

reader = NibabelIOWithReorient()
image, properties = reader.read_images(["ct.nii.gz"])
predictor = LesionParsePredictor()
masks, records = predictor.predict_single_image(image, ["liver lesion", "kidney"])
# masks: one uint8 mask per prompt, on the grid of `image`
# records: the request and the text answers for every prompt
reader.write_seg(masks[0], "liver_lesion.nii.gz", properties)
```

A CT with 60 slices takes about 8 seconds on an RTX 3090 and one with 440 slices about 30 seconds. Every further prompt on the same scan adds about two thirds of that.

### Prompts

LesionParse was trained on fixed request sentences, so **your prompt is placed into one of these sentences** before it is sent to the model:

| Prompt | Request sent to the model | Mask |
|---|---|---|
| `liver lesion` | `Segment any liver lesions.` | all liver lesions |
| `liver` | `Examine the liver for lesions.` | all lesions in the liver |
| `lesions` | `Find all lesions in this scan.` | all lesions in the scan |

The request is printed for every prompt and stored in `ct_answers.json`. Any finding can be asked for. The 422 findings and the organs seen in training are listed in `prompts.json` in the model folder, and a prompt outside this list still runs with a note that names similar trained findings.

`--free-text` (`free_text=True` in Python) sends your text unchanged. We do not recommend it, because outside the training sentences the model may answer in text without a mask.

### Good to know

- **Semantic, not instance segmentation.** Each prompt returns one mask with all lesions that match it. LesionParse does not pick out a single lesion: "the largest liver lesion" or "the 2 cm lesion in segment 7" still returns all liver lesions. It is therefore not made for grounding individual report findings as in ReXGroundingCT. To separate lesions, split the mask into connected components. Lesions that touch stay merged.
- LesionParse segments lesions, not organs.
- Give it the whole CT scan in its native spacing. A small crop around a lesion gives poor results.
- The scan is processed in overlapping windows of 192³ voxels. The model answers for every window and predicts a mask only where its answer ends with `[SEG]`.

---

## Training on clinical reports

Most CT exams have a radiology report but no mask. LesionParse uses these reports as supervision:

- **Data**: 315K routine CT studies with their reports, acquired from 2008 onward at [Providence](https://www.providence.org/), a health network of more than 1,000 clinics across seven US states.
- **Conversion**: a language model turns every report into questions and answers about localized findings, which yields 4.4M question-answer pairs.
- **Reports**: about 10% of the pairs describe a tumor. The rest covers normal anatomy, benign findings and other abnormalities, which lesion masks rarely contain.

The full prompt of the conversion step is in [`lesionparse/report_extraction`](lesionparse/report_extraction). The reports themselves are not part of this release.

---

## 📚 Citation

If you find our work useful, please consider citing:

```bibtex
@article{rokuss2026lesionparse,
      title={LesionParse: Learning 3D Lesion Segmentation from Masks and Routine Radiology Reports through Visual Understanding},
      author={Rokuss, Maximilian and Valanarasu, Jeya Maria Jose and Usuyama, Naoto and Zambrano Chaves, Juan Manuel and Zhao, Theodore Zhengde and Tan, Reuben and Wong, Cliff and Bagga, Jaspreet and Qin, Guanghui and Zhang, Sheng and Yim, Wen-wai and Preston, Sam and Lozano, Alejandro and Kirchhoff, Yannick and Bifulco, Carlo and Leidner, Rom and Wei, Mu and Gao, Jianfeng and Maier-Hein, Klaus and Naumann, Tristan and Poon, Hoifung},
      journal={arXiv preprint arXiv:2612.19815},
      year={2026}
}
```

---

## License and Disclaimer

The code is licensed under [Apache-2.0](LICENSE) and the model weights under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). LesionParse is a research model. It is not a medical device and must not be used for diagnosis, treatment decisions or any other clinical purpose.

---

## 📬 Contact

For questions, issues, or collaborations, please contact:

📧 maximilian.rokuss@dkfz-heidelberg.de / jeyamariajose7@gmail.com

<br>

<p align="center">
  <img src="documentation/assets/LesionParseLogos.png" alt="Microsoft, Providence"/>
</p>
