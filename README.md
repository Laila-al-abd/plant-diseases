# Plant disease recognition under real-world conditions

Course project. The model learns from lab photos (PlantVillage) and is tested on real-world photos (PlantDoc).

## Step 1: new backgrounds for the lab photos

Lab photos all have a plain table behind the leaf, and a model can use that table as a shortcut.
`notebooks/01_field_backgrounds.ipynb` cuts each training leaf out and pastes it on a random texture, with random light and blur.

![Before and after](slide_images/1_before_after.png)

**Shortcut check (E0).** A random forest sees only 8 pixels from the edge of each photo and guesses the class.
Test: 10,709 photos of the authors' leaf-respecting test split.

| Photos | Accuracy | Always answering the biggest class |
|---|---|---|
| Original lab photos | 44.9% | 9.2% |
| Field-style photos | 12.7% | 9.2% |

**Known limits**
- The textures are general (fabric, stone, straw and so on), not photos of real fields.
- Healthy corn leaves fill the whole photo, so they have almost no background to replace.
- Some cut-outs keep a little shadow or lose a small piece of leaf.
- About 24% of the photos have no leaf number, so the split by leaf is approximate for them.

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Laila-al-abd/plant-diseases/blob/main/notebooks/01_field_backgrounds.ipynb)

Open the notebook in Google Colab and choose `Runtime` > `Run all`. No GPU is needed.
The full photo set is not in this repository because it is too large. The notebook rebuilds it and saves it to Google Drive.

## Sources

- PlantVillage: Mohanty, Hughes and Salathé (2016), [dataset](https://github.com/spMohanty/PlantVillage-Dataset). The leaf photos in `slide_images` are edited versions of theirs.
- DTD textures: Cimpoi et al. (2014), [dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/).
- DINOv2: Oquab et al. (2023), [code and weights](https://github.com/facebookresearch/dinov2).

## Experiments E3 and E4: frozen DINOv2

`notebooks/04_train_dinov2.ipynb` keeps Meta's DINOv2 (ViT-S/14) frozen and trains only one linear layer on top of it. One run does both experiments: the original lab photos (E3) and the photos with new backgrounds from notebook 01 (E4).
The split, the tests and the saved files are the same as for E1 and E2, and the notebook shows all experiments in one table. It needs a GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Laila-al-abd/plant-diseases/blob/main/notebooks/04_train_dinov2.ipynb)
