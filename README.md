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

## Experiments E1 and E2: ResNet-50

`notebooks/03_train_resnet50.ipynb` fine-tunes ResNet-50 (every layer learns) and tests it on the lab test photos and on 2,576 web photos ([PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)).
One setting chooses the training photos: the original lab photos (E1) or the photos with new backgrounds from notebook 01 (E2). It needs a GPU, and it saves the probabilities of all 38 classes for every tested photo to Google Drive.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Laila-al-abd/plant-diseases/blob/main/notebooks/03_train_resnet50.ipynb)

## Sources

- PlantVillage: Mohanty, Hughes and Salathé (2016), [dataset](https://github.com/spMohanty/PlantVillage-Dataset). The leaf photos in `slide_images` are edited versions of theirs.
- DTD textures: Cimpoi et al. (2014), [dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/).
