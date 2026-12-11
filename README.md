# Human Face Emotions

A facial expression classifier over five classes - angry, fear, happy, sad and
surprise - built from a flat pixel representation and a multilayer perceptron.
The project compares six combinations of depth, feature scaling, activation and
optimiser to see which choices actually matter on this data.

## Data

The [Human Face Emotions](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions)
dataset: 59,099 greyscale 48x48 images in five class folders. Each image is
flattened to 2,304 pixel features, with no hand-crafted descriptors.

The dataset is not in this repository. Set `dataset` in the first cell to the
folder that holds the five class directories.

## Pipeline

1. Every image is read in greyscale, resized to 48x48, flattened and paired with
   its class index.
2. An 80/20 stratified split gives 47,279 training and 11,820 test images.
3. Two scalings are prepared from the training half only: MinMax to [0, 1] and
   standardisation.
4. A PCA fitted on the standardised training half keeps 100 components, down
   from 2,304, for the one experiment that uses it.

## Models

Three shapes, all ending in a 5-way softmax:

- **Shallow**: one hidden layer of 128 units.
- **Deep**: 512, 256, 128, 64, with batch normalisation after the first three
  and dropout at 0.3, 0.3, 0.2.
- **Wide**: 1024 and 512, dropout 0.4 after each.

Training is 30 epochs at batch size 64. The deep runs use Adam at 5e-4, the
shallow and wide runs Adam at 1e-3, and one shallow run uses SGD at 0.01 to see
what the optimiser alone is worth.

## Results

Test accuracy on the 11,820 held-out images:

| Experiment | Test accuracy | Test loss |
|---|---|---|
| Deep + standard + ReLU + Adam | **72.13%** | 0.781 |
| Deep + PCA(100) + ReLU + Adam | 70.99% | 0.784 |
| Shallow + standard + tanh + SGD | 70.45% | 0.901 |
| Wide + standard + ReLU + Adam | 54.80% | 1.094 |
| Shallow + MinMax + ReLU + Adam | 49.37% | 1.247 |
| Deep + MinMax + ReLU + Adam | 45.77% | 1.301 |

Per-class report for the best model:

```
              precision  recall  f1-score  support
Angry             0.73    0.61      0.66     2030
Fear              0.69    0.53      0.60     1946
Happy             0.80    0.84      0.82     3688
Sad               0.60    0.73      0.66     2511
Surprise          0.79    0.81      0.80     1645
accuracy                              0.72    11820
```

Two things stand out. Standardisation is worth about 26 points: the deep model
goes from 45.77% to 72.13% with the same architecture, optimiser and activation,
changing nothing but the scaling. With inputs squeezed into [0, 1] and no zero
mean, the ReLU stack barely learns in 30 epochs. And PCA to 100 components costs
only about a point against the full 2,304 pixels, which says most of the signal
sits in a small subspace.

## Running it

```bash
pip install tensorflow scikit-learn opencv-python numpy pandas matplotlib seaborn
jupyter notebook HumanFaceEmotions.ipynb
```

## Limits and next steps

- Fear is the weak class (0.60 F1), and angry and sad are the two the model
  confuses most. Both are where a pixel MLP runs out of road.
- A small CNN on the raw 48x48 images is the natural next step and would likely
  reach 65-70% overall; this notebook is the MLP baseline to beat.
- The split is a single stratified hold-out, not cross-validated.
