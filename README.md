<div align="center">

# CVTYP - Forest Cover Type: Random Splits, Neighbouring Cells and a Wilderness Area Never Seen
### 581,012 Cells of 30 m in the Roosevelt National Forest, LightGBM under Three Splits and a Nearest-Neighbour Probe

<br/>

![Data](https://img.shields.io/badge/Data-UCI%2031%20Covertype-111827?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Models-LightGBM%20%7C%201--NN-0F766E?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**Covertype is a classic benchmark: predict the dominant tree species of a 30 m cell from terrain and soil. A random split gives 87.6 %. A model meant to map a forest is used on land it has not seen; trained on three wilderness areas and tested on the fourth, it gives 41 to 58 %.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>87.6 → 40.6-57.7 %</h2><sub>LightGBM accuracy, random 80/20 vs one wilderness area held out</sub></td>
<td align="center"><h2>91.4 %</h2><sub>copying the most similar training cell on a random split: better than LightGBM</sub></td>
<td align="center"><h2>2 of 4</h2><sub>held-out areas where LightGBM does worse than always guessing the area's main species</sub></td>
<td align="center"><h2>1</h2><sub>species (Cottonwood/Willow) found in a single area</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Design](#problem--design)
2. [Data Audit](#data-audit)
3. [Results](#results)
4. [Visual Evidence](#visual-evidence)
5. [Limits](#limits)
6. [Quickstart & Reproduction](#quickstart--reproduction)
7. [Project Structure](#project-structure)
8. [Conclusion](#conclusion)
9. [Author](#author)

---

## Problem & Design

- **Data:** UCI "Covertype" (id 31), Blackard and Dean (1999): 581,012 cells, 10 terrain variables (elevation, slope, distances to water, roads and fire points, hill shade), 40 soil types, 4 wilderness areas, 7 cover types.
- **Inputs:** the 10 terrain variables and the soil type. The wilderness area is not an input: it defines the spatial hold-out.
- **Three splits for LightGBM** (300 trees, 127 leaves):
  1. random 80/20;
  2. the original benchmark: train on the first 15,120 cells (2,160 per class), test on the rest;
  3. leave one area out: train on three wilderness areas, test on the fourth.
- **Nearest-neighbour probe:** a 1-NN on the standardised terrain variables, scored on 20,000 test cells per split. If copying the closest training cell works very well, test cells have near-twins in training.

---

## Data Audit

| Area | Cells | Spruce/Fir | Lodgepole Pine | Ponderosa Pine | Cottonwood/Willow | Aspen | Douglas-fir | Krummholz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rawah | 260,796 | 105,717 | 146,197 | 0 | 0 | 3,781 | 0 | 5,101 |
| Neota | 29,884 | 18,595 | 8,985 | 0 | 0 | 0 | 0 | 2,304 |
| Comanche Peak | 253,364 | 87,528 | 125,093 | 14,300 | 0 | 5,712 | 7,626 | 13,105 |
| Cache la Poudre | 36,968 | 0 | 3,026 | 21,454 | 2,747 | 0 | 9,741 | 0 |

- No duplicate rows; every row has exactly one area and one soil type; all 40 soil types are used.
- **Each area has its own forest.** Cache la Poudre is low-elevation Ponderosa and Douglas-fir country with no Spruce/Fir; Cottonwood/Willow grows nowhere else.
- The first 15,120 rows are balanced (2,160 per class): the benchmark split trains on a balanced sample and tests on the natural mix.

---

## Results

| Split | Accuracy | Balanced accuracy |
|---|---:|---:|
| Random 80/20 | **87.6 %** | 78.1 % |
| Benchmark: first 15,120 cells | 76.0 % | 88.1 % |

| Held-out area | Test cells | Accuracy | Balanced accuracy | Main species share | Cells of a species absent from training |
|---|---:|---:|---:|---:|---:|
| Rawah | 260,796 | 57.7 % | 42.5 % | 56.1 % | 0 % |
| Neota | 29,884 | **50.7 %** | 44.9 % | 62.2 % | 0 % |
| Comanche Peak | 253,364 | 57.0 % | 30.5 % | 49.4 % | 0 % |
| Cache la Poudre | 36,968 | **40.6 %** | 30.8 % | 58.0 % | 7.4 % |

| 1-nearest-neighbour, terrain only | Accuracy |
|---|---:|
| Random 80/20 | **91.4 %** |
| Rawah held out | 44.4 % |
| Neota held out | 51.1 % |
| Comanche Peak held out | 53.0 % |
| Cache la Poudre held out | 38.8 % |

- **On a random split, a lookup beats the model.** Copying the most similar training cell (91.4 %) does better than LightGBM (87.6 %): adjacent 30 m cells share terrain and species, so the random test set is mostly made of neighbours of training cells.
- **On a new area, the model is barely useful.** 41 to 58 % accuracy; in Neota and Cache la Poudre, worse than always answering the area's main species.
- **Only part of the drop is a missing class.** Cache la Poudre has 7.4 % Cottonwood/Willow, which the model cannot predict when that area is held out; the other three areas have no unseen class and still fall to 51-58 %.
- **The balanced benchmark changes the question.** Trained on a balanced sample, the model favours rare classes: higher balanced accuracy (88.1 %), lower plain accuracy (76.0 %).

---

## Visual Evidence

<p align="center"><img src="images/cvtyp_split_accuracy.png" width="85%"/></p>
<p align="center"><img src="images/cvtyp_nearest_neighbour.png" width="80%"/></p>
<p align="center"><img src="images/cvtyp_area_class_mix.png" width="80%"/></p>

---

## Limits

- The dataset has no coordinates, so spatial blocks inside an area cannot be built; the wilderness area is the only spatial unit available.
- Four areas only: each hold-out is one sample of "new land", with its own mix of species.
- One model and default settings. The point is the gap between splits, not the best score.

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py (about 20 minutes on 4 cores)
python -m pytest -q             # 8 tests
```

The UCI archive is committed in `data/raw/covertype.zip` (11 MB, downloaded again if removed). The notebook `notebooks/cvtyp_forest_cover_spatial_study.ipynb` runs the pipeline and shows every table and figure.

---

## Project Structure

```text
CVTYP/
├── main.py
├── data/raw/covertype.zip
├── src/
│   ├── core/            # config, contracts
│   ├── ingestion/       # archive, one-hot checks, area and soil decoding, audit
│   ├── modeling/        # LightGBM, 1-nearest-neighbour probe
│   ├── evaluation/      # random, benchmark, leave-one-area-out, neighbour probe
│   └── visualization/
├── notebooks/
├── artifacts/results.json
├── tests/
└── images/
```

---

## Conclusion

A random split of a map measures interpolation between neighbouring cells. If the model is meant to map land that was not surveyed, the test must be land that was not surveyed. Here that test turns an 88 % model into one that, on two of four areas, does not beat the simplest guess.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Blackard, J. A. and Dean, D. J. (1999), "Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables", Computers and Electronics in Agriculture 24; UCI Machine Learning Repository, id 31, CC BY 4.0. Source: US Forest Service and US Geological Survey.
