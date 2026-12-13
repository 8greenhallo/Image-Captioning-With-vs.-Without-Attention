# Image Captioning: With vs. Without Attention

## 📌 Project Overview

This project builds an **image captioning** system that generates a natural-language
description for a photo. It is implemented as two variants of the same CNN-encoder /
LSTM-decoder pipeline on the **Flickr8k** dataset:

- **Without attention**: the image feature vector and the text sequence are merged
  with a simple `add` operation before the output layers.
- **With attention**: the image feature is passed through a Keras `Attention` layer
  together with the decoder's LSTM outputs, and the result is concatenated before the
  output layers.

Both variants share the same data pipeline, vocabulary, train/test split, training
schedule, and evaluation (BLEU-1 / BLEU-2 on a held-out test split), so the two
notebooks can be compared directly.

---

## 📜 Abstract

Image captioning requires a model to bridge computer vision and natural language
processing: the image must be encoded into a representation the language model can
condition on. A common baseline encodes the image once with a pretrained CNN (VGG16)
and feeds that single vector into an LSTM decoder. Attention mechanisms were introduced
to let the decoder focus on different parts of the input at each generation step.
This project implements both designs under near-identical conditions and reports BLEU
scores for each.

---

## 🚀 Key Features

- **Transfer learning**: image features are extracted with a pretrained **VGG16**
  (ImageNet weights, `fc2` layer, 4096-dimensional output) and kept frozen.
- **Text preprocessing pipeline**: lowercasing, removal of non-alphabetic characters,
  removal of single-character tokens, and `startseq` / `endseq` markers.
- **Memory-efficient data generator**: yields `(image_feature, partial_caption)` →
  `next_word` batches on the fly instead of materializing all training pairs.
- **Two decoder variants** for comparison.
- **Automatic environment detection** (Kaggle / Colab / local) for dataset paths.
- **Evaluation**: corpus-level BLEU-1 and BLEU-2 on a held-out 10% test split, plus
  qualitative demos comparing generated captions against the five ground-truth
  captions per image.

---

## 📁 Project Structure

```
image_captioning/
├── README.md
├── with_attention/
│   └── image-captioning-using-with-attention-mechanism.ipynb
└── without_attention/
    └── Image_Captioning_Using_Without_Attention_Mechanism.ipynb
```

> Both notebooks save their model to `WORKING_DIR/best_model.h5`. Keep them in separate
> folders (as shown above), or rename the output file, so one run does not overwrite
> the other's model.

---

## 🧠 Model Architectures

### Shared components
| Component | Configuration |
|---|---|
| Image encoder | VGG16 (ImageNet), `layers[-2]` output → 4096-d, frozen |
| Text embedding | `Embedding(vocab_size, 256, mask_zero=True)` |
| Decoder LSTM | `LSTM(256)` |
| Output head | `Dense(256, relu)` → `Dense(vocab_size, softmax)` |
| Loss / optimizer | Categorical cross-entropy, Adam (default learning rate) |

### Without attention (`without_attention/`)
```
image (4096) → Dropout(0.4) → Dense(256, relu) ─────────────┐
                                                             add → Dense(256, relu) → Dense(vocab, softmax)
caption (34) → Embedding(256) → Dropout(0.4) → LSTM(256) ───┘
```

### With attention (`with_attention/`)
```
image (4096) → Dense(256, relu) → Reshape(1, 256) ──────────────┐
                                                                 Attention → Concatenate → last timestep
caption (34) → Embedding(256) → LSTM(256, return_sequences) ────┘                  ↓
                                                    Dense(256, relu) → Dense(vocab, softmax)
```

> ⚠️ The two variants also differ in dropout: the without-attention model uses
> `Dropout(0.4)` on the image and text branches, while the with-attention model does
> not. The comparison therefore measures the combined effect of these changes, not
> attention alone. See [Known Limitations](#️-known-limitations).

---

## 📊 Dataset

**Flickr8k** (via Kaggle: `adityajn105/flickr8k`)

- 8,091 images, each with 5 human-written captions (about 40,455 captions in total).
- Split: **90% train / 10% test** by image ID. The first 90% of image IDs in the caption
  mapping go to training; the remaining 10% are held out.
- Vocabulary size: **8,768** tokens (Keras `Tokenizer`, fit on the cleaned training captions).
- Maximum caption length: **34** tokens.

---

## 📈 Results

Evaluated with corpus-level BLEU on the held-out test split (about 810 images), using
greedy decoding.

| Model | BLEU-1 | BLEU-2 | Final training loss | Epochs |
|---|---|---|---|---|
| Without attention | **0.5169** | **0.2930** | 2.61 | 20 configured* |
| With attention | **0.5347** | **0.3125** | 1.84 | 20 |

*The without-attention notebook's saved output shows 10 epoch logs even though the
training cell is configured for 20 epochs. The reported loss is the last logged value.

The with-attention model achieves higher BLEU-1 (+0.018) and BLEU-2 (+0.020) and a lower
training loss. However, see the limitations below before attributing this gain to the
attention mechanism.

### Example output (with attention)
```
File name: 1001773457_577c3a7d70.jpg
Actual:    startseq black dog and spotted dog are fighting endseq
           startseq black dog and tricolored dog playing with each other on the road endseq
           ...
Predicted: startseq black dog and white dog with brown spots are staring at each other in ...
```

---

## 🛠️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>/image_captioning
```

### 2️⃣ Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install tensorflow numpy pillow matplotlib nltk tqdm kaggle
```

Both notebooks were run on Kaggle with Python 3.13 and Keras 3 (the with-attention
notebook), and with TensorFlow 2.x on Python 3.7 (the without-attention notebook). The
code should work with TensorFlow 2.x, but no pinned `requirements.txt` is provided for
this subproject.

### 4️⃣ Kaggle access (only if the dataset is not already mounted)
On Kaggle, the notebooks read Flickr8k from `/kaggle/input/...` and need no extra setup.
Elsewhere, they fall back to `kaggle datasets download`, which requires a Kaggle API token:

1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → **API** →
   **Create New Token** to download `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`
   (Windows: `%USERPROFILE%\.kaggle\kaggle.json`).

VGG16 ImageNet weights are downloaded automatically by Keras on first use.

---

## ▶️ Usage

Run each notebook **top to bottom in a single session**. Both notebooks follow the
same sequence:

| Step | What it does | Output |
|---|---|---|
| 1. Load libraries | Imports TensorFlow/Keras and NLTK BLEU | none |
| 2. Set global variables | Detects Kaggle / Colab / local and sets `BASE_DIR`, `WORKING_DIR` | Printed paths |
| 3. Prepare dataset | Downloads Flickr8k if not already present | `Images/`, `captions.txt` |
| 4. Load VGG16 and extract features | Runs all 8,091 images through VGG16 | `features.pkl` in `WORKING_DIR` |
| 5. Load and clean captions | Lowercases, strips non-letters, adds `startseq` / `endseq` | Caption mapping |
| 6. Tokenize | Builds vocabulary, computes `vocab_size` and `max_length` | `vocab_size = 8768`, `max_length = 34` |
| 7. Train/test split | 90% / 10% by image ID | `train`, `test` lists |
| 8. Data generator | Streams training batches | none |
| 9. Build model | Attention or no-attention decoder | Model summary |
| 10. Train | 20 epochs, batch size 32 | Loss per epoch |
| 11. Save model | Saves `best_model.h5` | File in `WORKING_DIR` |
| 12. Evaluate | Greedy decoding on the test split, BLEU-1/2 | Printed scores |
| 13. Visualize | Shows the image with actual and predicted captions | Figures |

### Running on Kaggle (recommended)
1. Create a notebook and add the **Flickr8k** dataset via *Add data*.
2. Enable **GPU** in the notebook settings. Training took roughly 1,400 seconds per epoch
   in the saved runs, so a GPU is strongly recommended.
3. Upload the notebook and choose *Run All*.

### Running locally
```bash
jupyter notebook without_attention/Image_Captioning_Using_Without_Attention_Mechanism.ipynb
```
Make sure the Flickr8k folder (containing `Images/` and `captions.txt`) is at the path
set in `set_global_var()`.

### Generating a caption for your own image
After training, the notebooks provide `generate_caption(image_name)` for dataset images.
To caption a new image, extract its VGG16 feature with the same preprocessing and call
`predict_caption`:

```python
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
import numpy as np

# Feature extractor: VGG16 up to the fc2 layer (same as the notebooks)
vgg = VGG16()
extractor = Model(inputs=vgg.inputs, outputs=vgg.layers[-2].output)

img = load_img("my_photo.jpg", target_size=(224, 224))
arr = preprocess_input(np.expand_dims(img_to_array(img), axis=0))
feature = extractor.predict(arr, verbose=0)   # shape (1, 4096)

print(predict_caption(model, feature, tokenizer, max_length))
```

---

## ⚠️ Known Limitations

- **The "attention" in the with-attention model is effectively inactive.** The Keras
  `Attention` layer is called with the image projection as its *value* input, and that
  input has a sequence length of **1** (`Reshape((1, 256))`). A softmax over a single
  element always returns 1, so the attention weights are constant and the layer simply
  passes the image vector through. The notebook confirms this with a warning: *"softmax
  over axis -1 of a tensor of shape (None, 34, 1). This axis has size 1."* The reported
  improvement therefore cannot be attributed to attention. Making the attention
  meaningful requires a spatial image representation, for example VGG16 `block5_conv3`
  features reshaped to `(49, 512)` (a 7×7 grid), instead of a single 4096-d vector.
- **Confounded comparison.** The two variants differ in dropout (present only in the
  without-attention model) and in how image and text features are merged (`add` vs.
  `Attention` + `Concatenate`). A clean ablation would change only the attention step.
- **Single run, no variance estimate.** Each model was trained once. The BLEU differences
  (about 0.02) fall within the range that random seed changes can produce on an
  810-image test set.
- **Greedy decoding.** Captions are generated by taking the argmax at each step.
  Beam search usually improves BLEU and is a straightforward next step.
- **Small test set and limited metrics.** About 810 test images. BLEU is computed at the
  corpus level and does not capture fluency or semantic correctness. Consider adding
  METEOR, CIDEr, or a human evaluation.
- **No validation split or early stopping.** The test split is used once at the end, and
  training runs for a fixed number of epochs.
- **Frozen encoder.** VGG16 is not fine-tuned on Flickr8k.
- **Legacy model format.** `best_model.h5` uses the HDF5 format, which Keras 3 treats as
  legacy. Saving as `.keras` is recommended for new runs.
- **Saved output mismatch.** The without-attention notebook is configured for 20 epochs,
  but its saved output contains 10 epoch logs. Re-run the training cell to confirm the
  final loss.

---

## 🎯 Future Work

- Replace the single pooled VGG16 vector with spatial grid features, so the attention
  layer has a meaningful sequence to attend over.
- Run a controlled ablation that changes only the attention step, with matched dropout
  and merge operations.
- Add beam search decoding and report BLEU-3/BLEU-4 and METEOR/CIDEr.
- Repeat each experiment over several random seeds and report mean ± standard deviation.
- Fine-tune the CNN encoder, or swap VGG16 for a stronger backbone such as ResNet or a
  ViT encoder.

---

## 📚 Technologies Used

- Python
- TensorFlow / Keras (VGG16, LSTM, Attention, Embedding)
- NumPy, Pillow, Matplotlib
- NLTK (BLEU score)
- tqdm
- Kaggle API (dataset download)

---

## 👤 Author

**Vu Ngoc Tra My**: model implementation, training, and evaluation.

---

## 📝 License

This project is intended for educational and research purposes. The Flickr8k dataset is
subject to its own license terms on Kaggle.
