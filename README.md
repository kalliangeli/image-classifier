# Image Classifier Project

A deep-learning image classifier for the [Oxford 102 Flowers](http://www.robots.ox.ac.uk/~vgg/data/flowers/102/) dataset, built with PyTorch and transfer learning. The project uses a pretrained VGG-16 (batch normalisation) backbone with a custom classifier head trained to recognise 102 flower species.

## Project structure

```
Image_Classifier_Project/
├── Image_Classifier_Project.ipynb   # Full notebook workflow (train, evaluate, visualise)
├── train.py                         # CLI script to train the model and save a checkpoint
├── predict.py                       # CLI script to classify a flower image
├── utils.py                         # Shared utilities (checkpoint save/load, label mapping)
├── cat_to_name.json                 # Mapping from class index to flower name
├── run_train.sh                     # Slurm job script for training on a GPU cluster
├── run_predict.sh                   # Slurm job script for inference on a GPU cluster
└── flowers/                         # Dataset (not included -- see Setup below)
    ├── train/
    ├── valid/
    └── test/
```

## Setup

### 1. Environment

Python 3.8+ with the following packages:

```
torch
torchvision
pillow
numpy
matplotlib
```

Install with:

```bash
pip install torch torchvision pillow numpy matplotlib
```

### 2. Dataset

Download and extract the Oxford 102 Flowers dataset:

```bash
wget https://s3.amazonaws.com/content.udacity-data.com/nd089/flower_data.tar.gz
tar xzf flower_data.tar.gz
mv flower_data flowers
rm flower_data.tar.gz
```

### 3. Label mapping

If `cat_to_name.json` is not already present:

```bash
wget https://raw.githubusercontent.com/udacity/aipnd-project/master/cat_to_name.json
```

## Usage

### Notebook

Open `Image_Classifier_Project.ipynb` in Jupyter and run all cells. The notebook walks through data loading, training, evaluation, and a visual sanity check.

### Command-line training

```bash
python train.py --data_dir flowers --arch vgg16 --epochs 5 --learning_rate 0.001 --hidden_units 4096 --gpu gpu --save_dir checkpoint.pth
```

| Argument           | Default        | Description                              |
|--------------------|----------------|------------------------------------------|
| `--data_dir`       | `flowers`      | Root directory of the dataset            |
| `--arch`           | `vgg16`        | Pretrained torchvision model name        |
| `--epochs`         | `5`            | Number of training epochs                |
| `--learning_rate`  | `0.001`        | Adam optimiser learning rate             |
| `--hidden_units`   | `4096`         | Hidden layer size in the classifier head |
| `--gpu`            | `gpu`          | `gpu` for CUDA, anything else for CPU    |
| `--save_dir`       | `checkpoint.pth` | Path to save the trained checkpoint    |

### Command-line prediction

```bash
python predict.py checkpoint.pth --filepath flowers/test/1/image_06743.jpg --topk 5 --category_names cat_to_name.json --gpu gpu
```

| Argument             | Default                              | Description                          |
|----------------------|--------------------------------------|--------------------------------------|
| `checkpoint`         | (required)                           | Path to the saved checkpoint         |
| `--filepath`         | `flowers/test/100/image_07926.jpg`   | Image to classify                    |
| `--topk`             | `5`                                  | Number of top predictions to show    |
| `--category_names`   | `cat_to_name.json`                   | JSON file mapping indices to names   |
| `--gpu`              | `gpu`                                | `gpu` for CUDA, anything else for CPU|

### Running on a Slurm cluster

```bash
sbatch run_train.sh        # submit training job
squeue -u $USER            # check job status
tail -f train_*.log        # monitor progress

sbatch run_predict.sh      # submit prediction job after training completes
cat predict_*.log          # view results
```

Edit the `module load` and environment activation lines in the `.sh` scripts to match your cluster's setup.

## Approach

1. **Transfer learning** -- VGG-16-BN pretrained on ImageNet provides the convolutional feature extractor. All backbone weights are frozen.
2. **Custom classifier** -- A two-layer fully connected head (25088 -> 4096 -> 102) with ReLU, dropout (0.2), and LogSoftmax replaces the original VGG classifier.
3. **Training** -- Adam optimiser with NLLLoss. Training images are augmented with random rotation, resized crops, and horizontal flips. Validation and test images use deterministic resize and center crop.
4. **Evaluation** -- Test-set accuracy is reported after training. A sanity-check visualisation shows the input image alongside a bar chart of top-5 predicted classes.

## Acknowledgements

Dataset: Nilsback, M-E. and Zisserman, A. "Automated flower classification over a large number of classes." Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing, 2008.

Project structure based on the Udacity AI Programming with Python Nanodegree.
