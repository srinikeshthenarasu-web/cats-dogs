# Cat, Dog and Panda Image Classification using Transfer Learning

A PyTorch image-classification project that uses a pretrained **ResNet18** model to classify images into three categories: **cat, dog, and panda**.

## Project features

- Kaggle dataset download
- CUDA/GPU availability check with CPU fallback
- Image preprocessing and training augmentation
- Transfer learning with frozen ResNet18 feature layers
- Custom classifier: 256-neuron fully connected layer, ReLU, Dropout (0.5), and 3-class output
- Adam optimizer and CrossEntropyLoss
- 12 training epochs by default
- Best checkpoint selected using validation accuracy
- Test loss, test accuracy, confusion matrix, classification report, and prediction examples
- Optional prediction function for a new image

## Repository structure

```text
cat-dog-panda-transfer-learning/
├── notebooks/
│   └── cat_dog_panda_transfer_learning.ipynb
├── requirements.txt
├── README.md
└── best_model.pth              # generated after training; not included initially
```

## 1. Requirements

- Python 3.9 or later
- PyTorch and Torchvision
- Optional NVIDIA GPU with compatible NVIDIA driver and CUDA-enabled PyTorch build
- Kaggle account and Kaggle API token

Install dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For a GPU-specific PyTorch installation, use the official selector:
https://pytorch.org/get-started/locally/

## 2. Verify CUDA

Run this in Python or in a notebook cell:

```python
import torch

print("CUDA available:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

If CUDA is unavailable, the notebook automatically uses CPU. On a local computer, confirm that an NVIDIA GPU and compatible driver are installed and that the installed PyTorch build supports CUDA. On Kaggle Notebooks, open **Settings → Accelerator → GPU**.

## 3. Download the Kaggle dataset

Dataset page:
https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images

Create an API token from your Kaggle account settings and configure `kaggle.json`.

- **Local:** place the token at `~/.kaggle/kaggle.json` (Windows users can follow Kaggle's documented credential setup).
- **Google Colab:** upload `kaggle.json` in the notebook and move it to `/root/.kaggle/kaggle.json`. The notebook includes commented Colab upload commands.

Do not commit `kaggle.json` or any API credentials to GitHub.

The notebook downloads and extracts the dataset with:

```bash
kaggle datasets download -d gpiosenka/cats-dogs-pandas-images -p ./data --unzip
```

The notebook searches the extracted folders for training and test splits and supports common class-folder spellings such as `cat`/`cats`, `dog`/`dogs`, and `panda`/`pandas`. If the archive has a different layout, update the `train_dir`, `val_dir`, and `test_dir` paths in the dataset-discovery cell.

## 4. Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Open:

`notebooks/cat_dog_panda_transfer_learning.ipynb`

Run all cells in order. The notebook:
1. Checks CUDA and chooses the available device.
2. Downloads and locates the dataset.
3. Resizes images to 224 × 224, normalizes with ImageNet mean/std, and applies random crop, horizontal flip, and rotation to training images.
4. Loads pretrained ResNet18 weights and freezes its pretrained layers.
5. Trains the replacement classifier for 12 epochs.
6. Saves the best validation-accuracy checkpoint as `best_model.pth`.
7. Reports test loss and accuracy and plots the confusion matrix and example predictions.

If the dataset does not include a validation split, 20% of the training set is used for validation.

## 5. Results

After running the notebook, record the actual values printed by the test evaluation cell:

| Metric | Value |
|---|---|
| Test loss | Fill in after running |
| Test accuracy | Fill in after running |
| Best validation accuracy | Fill in after running |

Results depend on the downloaded dataset, split, runtime, and training conditions. No performance values are pre-filled or fabricated.

## 6. Predict a new image

After training, use the bonus function in the notebook:

```python
predict_image("path/to/your/image.jpg")
```

It displays the image and returns the predicted class and confidence.

## 7. GitHub

Before pushing:
- Include the notebook, `requirements.txt`, and this README.
- Optionally include `best_model.pth` if repository size limits permit.
- Do **not** include Kaggle API credentials, private tokens, or unnecessary copies of the dataset.
- If the dataset is too large, keep it out of Git and provide the Kaggle dataset link instead.

Example commands:

```bash
git init
git add README.md requirements.txt notebooks/
git commit -m "Add cat dog panda transfer learning project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

## References

- Kaggle dataset: https://www.kaggle.com/datasets/gpiosenka/cats-dogs-pandas-images
- PyTorch: https://pytorch.org/
- Torchvision models: https://pytorch.org/vision/stable/models.html
- PyTorch installation guide: https://pytorch.org/get-started/locally/
