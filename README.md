# colab-face-recognition

Face verification and identification in Google Colab on a **Tesla T4**, using:

- **MTCNN** for face detection and alignment
- **InceptionResnetV1** (VGGFace2 weights) for 512-d face embeddings
- **Cosine similarity** for matching

The notebook runs end to end: GPU check, install, dataset, embedding,
verification metrics, identification, a single-photo demo, and saving the
gallery.

## Open in Colab

1. Push this repository to GitHub.
2. Open `notebooks/face_recognition_t4.ipynb` in Colab. Direct link once pushed:

   ```text
   https://colab.research.google.com/github/<your-username>/colab-face-recognition/blob/main/notebooks/face_recognition_t4.ipynb
   ```

3. In Colab choose **Runtime -> Change runtime type -> T4 GPU**.
4. Run the cells from top to bottom. The first run installs `facenet-pytorch`
   and downloads the LFW demo dataset (~200 MB).

## What the notebook does

| Section | Output |
| --- | --- |
| GPU check | Device name, VRAM, compute capability, `nvidia-smi` line |
| Install | `facenet-pytorch` (torch, torchvision, sklearn, matplotlib are preinstalled on Colab) |
| Dataset | LFW identities with at least 20 photos, or your own zip of folder-per-person photos |
| Embedding | MTCNN detection + alignment, ResNet batches of 64, skipped-image count |
| Verification | Same/different pairs, ROC curve, AUC, EER, best cosine threshold, similarity histogram |
| Identification | Nearest-centroid gallery, top-1 and top-5 accuracy, per-identity classification report |
| Demo | Upload one photo, see top-5 gallery matches with similarity and MATCH / below-threshold verdict |
| Save | `face_gallery.npz` with gallery centroids and names (optional copy to Google Drive) |

## Dataset options

**A. LFW demo (default).** `sklearn.datasets.fetch_lfw_people` with
`min_faces_per_person=20`, `resize=0.8`, `color=True` gives 200x200 RGB images.
Raise `LFW_MIN_FACES` (for example to 50) for fewer identities and a faster run.

**B. Your own photos.** Zip a folder-per-person dataset:

```text
my_photos.zip
  alice/
    img1.jpg
    img2.jpg
  bob/
    ...
```

Set `USE_LFW = False` and `USE_UPLOAD = True`, run the dataset cell, and upload
the zip when prompted. Every identity needs at least two photos to be split into
gallery and probe sets.

## Metrics

- **ROC AUC**: probability that a random same-person pair scores higher than a
  random different-person pair. 1.0 is perfect, 0.5 is random.
- **Best threshold**: cosine similarity cut-off that maximises Youden's J
  (TPR - FPR). Predict "same person" when similarity >= threshold.
- **EER**: equal error rate, where false accept and false reject rates match.
- **Top-1 / top-5 accuracy**: nearest-centroid identification on held-out probe
  images.
- **Skip count**: images where MTCNN found no face. High skip counts usually
  mean the photos are too small, too dark, or not front-facing.

## T4 notes

- The T4 has 16 GB VRAM. MTCNN is the slow part of the pipeline; ResNet batches
  are fast in comparison.
- `torch.backends.cudnn.benchmark = True` is enabled for the fixed 160x160 crop.
- Detection time grows with image size. Downscale phone photos to about 1600 px
  on the long side first.
- Colab disconnects idle runtimes. Save `face_gallery.npz` to Google Drive if
  you want to reuse the gallery later.

## Repository layout

```text
colab-face-recognition/
  facerec.py                      pure-NumPy helpers (split, pairs, gallery, metrics)
  notebooks/face_recognition_t4.ipynb   the Colab notebook (self-contained)
  tools/build_notebook.py         rebuilds the notebook; embeds facerec.py verbatim
  tests/test_facerec.py           unit tests for the helpers
  requirements.txt
```

The notebook embeds `facerec.py` so it works standalone in Colab. If you edit
`facerec.py`, rebuild the notebook:

```bash
python tools/build_notebook.py
```

## Local tests

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v
python tools/build_notebook.py --check
```

The model cells (MTCNN, InceptionResnetV1, LFW download) are written for Colab
and are not executed by the local test suite.

## Responsible use

This project is for learning and for personal projects with people who
consented to have their photos used. Do not use it to identify strangers, for
surveillance, or in any way that breaks privacy law. Depending on where you
live, face recognition may be regulated (for example BIPA in Illinois or the
EU AI Act). You are responsible for how you use it.

## License

[MIT](LICENSE)
