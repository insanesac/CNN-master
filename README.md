# Scene Classification with CNN Features and Ensemble Models

A transfer-learning research project exploring how color representations influence scene classification. Rather than train a deep network from scratch on a small dataset, the experiment uses a pretrained Places205 CNN as a feature extractor, then trains conventional classifiers on its outputs.

## Experimental design

```mermaid
flowchart LR
 A[Scene images] --> B[Color-space conversion]
 B --> C[Pretrained Places205 CNN]
 C --> D[205-dimensional feature vectors]
 D --> E[Random Forest / Extra Trees / MLP]
 E --> F[Eight scene classes]
```

The original experiment used the Oliva–Torralba eight-class scene dataset, with 1,888 training images and 800 test images. Each image is represented by the pretrained network's 205 output values. RGB, HSV, YCbCr, Lab and grayscale/intensity variants allow comparisons across input representations.

## Repository contents

| Path | Purpose |
| --- | --- |
| [make_prediction_et.py](make_prediction_et.py) | Caffe-based preprocessing and feature extraction |
| [classifier.py](classifier.py) | Classifier training and evaluation experiments |
| [csv/](csv/) | Saved feature matrices and labels for the color-space experiments |
| [places205CNN_deploy_upgraded.prototxt](places205CNN_deploy_upgraded.prototxt) | Network definition |
| [solver.prototxt](solver.prototxt) | Caffe solver configuration |

## Reproduction notes

The original environment used Python 2.7, Caffe, Keras, Theano, OpenCV and scikit-learn. This is historical research code, not a modern turnkey package. The scripts contain hardcoded dataset paths and legacy imports; the checked-in classifier also contains an invalid leading bracket. Repair those issues and use compatible dependency versions before running. The original CNN weights are not included.

The saved CSV features provide a starting point for reimplementing the ensemble experiments with modern scikit-learn. No new benchmark or accuracy claims are made here.

See [LICENSE.txt](LICENSE.txt).
