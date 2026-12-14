# Machine Learning Project

An end-to-end machine learning project covering numerical regression,
image classification, and text classification, with a Streamlit GUI for
predictions.

## Project overview

  -----------------------------------------------------------------------
  Part              Task              Dataset           Main models
  ----------------- ----------------- ----------------- -----------------
  A                 Numerical         Bike Sharing      Linear
                    regression        Dataset           Regression, KNN
                                      (`hour.csv`)      Regressor

  B                 Image             Flowers           KNN Classifier,
                    classification    Recognition       Logistic
                                                        Regression,
                                                        K-Means

  C                 Text              BBC News          Logistic
                    classification                      Regression,
                                                        Linear SVM

  D                 GUI               Streamlit         Loads saved
                                      application       models; does not
                                                        train models
  -----------------------------------------------------------------------

The notebooks also include additional implementations and ensemble
experiments described below.

## Repository structure

``` text
ml-project/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── linear_regression_model.joblib
│   ├── knn_model.joblib
│   ├── preprocessor.joblib
│   ├── scratch_linear_regression_model.npz
│   ├── knn_linear_ensemble_model.joblib
│   ├── text_logreg.joblib
│   └── text_svm.joblib
├── part_a_numerical/
│   ├── data/
│   │   ├── hour.csv
│   │   └── processed/
│   └── notebooks/
│       ├── 01_eda_preprocessing.ipynb
│       ├── 02_linear_regression.ipynb
│       ├── 03_knn_regression.ipynb
│       ├── 04_model_comparison.ipynb
│       ├── 05_linear_regression_from_scratch.ipynb
│       ├── 06_knn_regression_ensamble.ipynb
│       └── 07_knn_and_linear_ensemble.ipynb
├── part_b_images/
│   ├── flowers_knn_logreg.ipynb
│   ├── preprocess.py
│   └── saved_models/
│       ├── knn.joblib
│       ├── logreg.joblib
│       └── kmeans.joblib
└── part_c_text/
    ├── part_c_text.ipynb
    ├── text_utils.py
    └── data/
        └── bbc/
```

Some generated or large artifacts may be created when the notebooks are
run and are not included in the repository archive.

## 1. Setup

### Requirements

-   Python 3.13 is recommended for the environment used to prepare the
    current notebooks and artifacts.
-   Git (optional, for cloning the repository).
-   An internet connection for downloading the Flowers Recognition
    dataset through `kagglehub` and for downloading NLTK stopwords if
    they are not already installed.

### Create an environment and install packages

From the repository root:

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

``` bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If NLTK cannot download its English stopword list automatically, run:

``` bash
python -c "import nltk; nltk.download('stopwords')"
```

## 2. Part A --- Numerical regression

### Dataset

The project uses the hourly Bike Sharing dataset (`hour.csv`),
containing 17,379 observations. The target is `cnt`, the total number of
bike rentals in an hour.

Dataset source: [UCI Bike Sharing
Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).

The `hour.csv` file is included in `part_a_numerical/data/`.

### Models and notebooks

Run the notebooks in this order:

1.  `01_eda_preprocessing.ipynb` --- EDA, feature selection, splitting,
    preprocessing, and saving the processed data.
2.  `02_linear_regression.ipynb` --- Scikit-learn Linear Regression.
3.  `03_knn_regression.ipynb` --- KNN Regressor and validation tuning of
    `n_neighbors`.
4.  `04_model_comparison.ipynb` --- comparison of Linear Regression and
    KNN.
5.  `05_linear_regression_from_scratch.ipynb` --- NumPy Linear
    Regression implementation and comparison with Scikit-learn.
6.  `06_knn_regression_ensamble.ipynb` --- Bagging KNN; tunes the number
    of estimators.
7.  `07_knn_and_linear_ensemble.ipynb` --- Voting Regressor combining
    KNN and Linear Regression.

The notebooks use relative paths. To avoid path errors, launch Jupyter
from the relevant notebook directory.

Example:

``` bash
cd part_a_numerical/notebooks
jupyter notebook
```

The EDA/preprocessing notebook must be run before the model notebooks
because it creates `data/processed/preprocessed_data.joblib`.

## 3. Part B --- Image classification

### Dataset

The project uses the five-class Flowers Recognition dataset:

-   daisy
-   dandelion
-   rose
-   sunflower
-   tulip

Dataset source: [Flowers Recognition ---
Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition/data).

The notebook downloads the dataset through `kagglehub` when it runs. A
network connection is therefore required for the first download.

The notebook output recorded 4,317 images. The stratified split
produced: - Training: 3,021 images - Validation: 648 images - Test: 648
images

### Models

The notebook `flowers_knn_logreg.ipynb` implements and evaluates:

-   KNN Classifier, tuning `k`, `weights`, and `metric` over 32
    combinations.
-   Multiclass Logistic Regression from scratch using NumPy, tuning
    learning rate and L2 regularization.
-   Scikit-learn Logistic Regression, tuning `C`.
-   K-Means clustering, tuning the number of clusters and mapping each
    cluster to its majority training label.

K-Means is unsupervised: it forms clusters without using class labels
during clustering. The cluster-to-class mapping is created afterward
using the training labels.


### Run the notebook

``` bash
cd part_b_images
jupyter notebook
```

Open and run `flowers_knn_logreg.ipynb` from top to bottom. It downloads
the dataset and creates the files in `part_b_images/saved_models/`.

## 4. Part C --- Text classification

### Dataset

The project uses the BBC News dataset containing 2,225 news articles in
five categories:

-   business
-   entertainment
-   politics
-   sport
-   tech

Dataset source: [BBC News dataset --- UCD Machine Learning
Group](http://mlg.ucd.ie/datasets/bbc.html).

The original article files are not included in this reduced project
archive. Download the original BBC dataset and extract it so the folder
structure is:

``` text
part_c_text/
└── data/
    └── bbc/
        ├── business/
        │   └── *.txt
        ├── entertainment/
        │   └── *.txt
        ├── politics/
        │   └── *.txt
        ├── sport/
        │   └── *.txt
        └── tech/
            └── *.txt
```
The dataset contains BBC-owned article content. Refer to the dataset's
accompanying `README.TXT` for its attribution and copyright notice.

### Models

The notebook `part_c_text.ipynb` includes:

-   Scikit-learn Logistic Regression, tuning `C` using validation Macro
    F1.
-   Linear SVM (`LinearSVC`), tuning `C` using validation Macro F1.
-   A NumPy multiclass Logistic Regression implementation, compared with
    Scikit-learn Logistic Regression.
-   A Hard Voting Ensemble combining the tuned Scikit-learn Logistic
    Regression and Linear SVM.

The final test evaluation reports accuracy, confusion matrices, and
per-class precision, recall, and F1-score.

### Run the notebook

``` bash
cd part_c_text
jupyter notebook
```

Open and run `part_c_text.ipynb` from top to bottom. The notebook saves
the TF-IDF vectorizer together with each trained Scikit-learn text model
in the root `models/` directory.

## 5. Part D --- Streamlit GUI

The GUI is implemented in `app.py`. It loads saved artifacts and makes
predictions; it does not train models.

The application has three tabs:

-   **Numerical:** predicts hourly bike rentals using the saved Linear
    Regression or KNN model and the saved preprocessing transformer.
-   **Image:** accepts an uploaded flower image and predicts using the
    saved KNN, NumPy Logistic Regression, or K-Means model.
-   **Text:** accepts a news article and predicts its category using the
    saved Scikit-learn Logistic Regression or Linear SVM model.

Run the GUI from the repository root:

``` bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to
open in your browser.

Before launching the GUI, make sure the required model files exist:

-   `models/linear_regression_model.joblib`
-   `models/knn_model.joblib`
-   `models/preprocessor.joblib`
-   `models/text_logreg.joblib`
-   `models/text_svm.joblib`
-   `part_b_images/saved_models/knn.joblib`
-   `part_b_images/saved_models/logreg.joblib`
-   `part_b_images/saved_models/kmeans.joblib`

If a model file is missing, run the corresponding notebook section that
saves it.
