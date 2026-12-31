# Laptop Price Predictor – Machine Learning Web Application

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-2563EB?style=for-the-badge)

An end-to-end **machine learning regression project** that estimates a laptop's price from its hardware and software configuration. The repository contains the source dataset, model-exploration and training notebooks, serialized Scikit-learn models, and two browser-based interfaces: a **Flask web application** and a **Streamlit application**.

The current normalized model is a **RandomForestRegressor** trained on 1,303 laptop records. It uses RAM, weight, manufacturer, laptop type, operating system, CPU, GPU, touchscreen support, and IPS display support to produce an estimated price. The estimate is converted from EUR to USD for display; it is a dataset-based estimate, not a live market quotation.

## Application Preview

![Laptop Price Predictor interface](docs/images/ui-preview.jpg)

## Key Features

- Estimate a laptop price from a browser-based specification form.
- Use **RAM**, **weight**, **company**, **laptop type**, **operating system**, **CPU**, **GPU**, **touchscreen**, and **IPS** display inputs.
- Run predictions through either **Flask** or **Streamlit**.
- Use a saved **Random Forest regression pipeline** for inference.
- Compare a Flask prediction with matching laptop configurations in the included dataset when an exact feature match is available.
- Display the estimate in **USD**, using an EUR-to-USD conversion rate of **1.17** by default.
- Re-train and evaluate the model with the included Jupyter notebooks.
- Apply input validation and request-protection controls in the Flask application.

## System Overview

The project has two connected workflows: **model training** and **prediction**. The training notebook prepares the dataset, builds and evaluates the preprocessing/model pipeline, and saves a model artifact. The Flask and Streamlit interfaces convert user selections into the feature format expected by that saved model. The diagrams below are rendered directly from Mermaid code in GitHub, rather than embedded as static diagram images.

### Model Workflow

```mermaid
flowchart LR
    A("Laptop CSV<br/>1,303 records") --> B("Inspect and prepare data")
    B --> C("Select 9 prediction features")
    C --> D("75% training / 25% test split")
    D --> E("Preprocessing branches")
    E --> F("ColumnTransformer")
    F --> G("RandomForestRegressor<br/>500 estimators")
    G --> H("Test-set evaluation<br/>+ 5-fold cross-validation")
    H --> I("Save fitted pipeline<br/>predictor_normalized.pickle")

    classDef clean fill:#fff,stroke:#111,color:#111,stroke-width:1.5px;
    class A,B,C,D,E,F,G,H,I clean;
```

### System Architecture

```mermaid
flowchart LR
    U("User<br/>Laptop specifications") --> F("Flask application")
    U --> S("Streamlit application")
    F --> M("Shared fitted model pipeline")
    S --> M
    M --> P("Predicted price<br/>EUR to USD × 1.17")
    F --> X("Flask-only dataset matching")
    X --> CSV("Source laptop CSV")

    classDef clean fill:#fff,stroke:#111,color:#111,stroke-width:1.5px;
    class U,F,S,M,P,X,CSV clean;
```

Flask and Streamlit independently map user inputs and load the same fitted normalized pipeline. Flask additionally performs an exact normalized-feature comparison against the source CSV; this comparison is not part of the Streamlit implementation.

### Feature Preprocessing

```mermaid
flowchart LR
    I("9 input features") --> N("Numeric features")
    I --> C("Categorical features")
    N --> NS("MinMaxScaler<br/>Ram_GB, Weight_KG")
    C --> CE("OneHotEncoder<br/>Company, TypeName, OpSys,<br/>CPU, GPU, Touchscreen, IPS")
    NS --> CT("ColumnTransformer")
    CE --> CT
    CT --> RF("RandomForestRegressor")

    classDef clean fill:#fff,stroke:#111,color:#111,stroke-width:1.5px;
    class I,N,C,NS,CE,CT,RF clean;
```


## Dataset and Input Features

The source dataset is stored at `model/data set/laptop_price.csv`. The normalized training notebook loads **1,303 records** and maps the raw data into the feature categories used by the web forms.

| Feature | Supported representation |
| --- | --- |
| RAM | Numeric capacity in GB |
| Weight | Numeric weight in kg |
| Company | Acer, Apple, Asus, Dell, HP, Lenovo, MSI, Toshiba, or Other |
| Laptop type | 2-in-1 Convertible, Gaming, Netbook, Notebook, Ultrabook, or Workstation |
| Operating system | Windows, Mac, Linux, or Other |
| CPU | Intel Core i3, Intel Core i5, Intel Core i7, AMD, or Other |
| GPU | Intel, AMD, or Nvidia |
| Touchscreen | Yes / No |
| IPS display | Yes / No |

The form exposes RAM values of 2, 4, 6, 8, 12, 16, 24, 32, and 64 GB. Weight is entered using the supported ranges shown in the interface. Training and inference use the same normalized feature names and category mapping so incoming form values match the model's expected input.

## Machine Learning Approach

The normalized training notebook builds a Scikit-learn **Pipeline** with a **ColumnTransformer**:

1. Numeric features (`Ram_GB` and `Weight_KG`) are scaled using **MinMaxScaler**.
2. Categorical features are transformed with **OneHotEncoder**, configured with `handle_unknown="ignore"` and `sparse_output=False`.
3. The transformed features are passed to a **RandomForestRegressor**.

The current normalized model configuration uses **500 trees** (`n_estimators=500`), `criterion="absolute_error"`, `min_samples_leaf=2`, `max_features=0.8`, `random_state=42`, and `n_jobs=-1`. The full preprocessing-and-model pipeline is serialized to `model/Website/Model/predictor_normalized.pickle`, which is loaded by both interfaces.

### Model Evaluation


The committed output in `normalized_model_training.ipynb` reports the following results on a 75% training / 25% test split (`test_size=0.25`, `random_state=42`):

| Metric | Recorded result | Meaning |
| --- | ---: | --- |
| **R² score** | **0.7363** | The model explains approximately 73.63% of target-price variance on this test split. |
| **MAE** | **€223.13** | Mean absolute prediction error on the test split. |
| **RMSE** | **€374.51** | Root mean squared prediction error on the test split. |
| **5-fold cross-validation MAE** | **€217.75 ± €15.49** | Mean and standard deviation across the five recorded folds. |

These values are the recorded results from the normalized training notebook; they do not guarantee performance on current laptop listings. The earlier `model building.ipynb` contains a separate model-comparison experiment. Its score should not be confused with the metrics of the normalized model used by the current applications. For regression, **R², MAE, and RMSE** are more informative than describing the result as “accuracy.”

## Technologies and Tools

**Programming language**
- Python

**Machine learning and data processing**
- Scikit-learn — preprocessing pipeline and Random Forest regression
- Pandas — dataset loading and feature preparation
- NumPy — numerical processing and metric calculations

**Application interfaces**
- Flask — web application and prediction handling
- Streamlit — alternative interactive prediction interface
- HTML and CSS — Flask templates and styling

**Development and model-training tools**
- Jupyter Notebook — data exploration and model training
- Python virtual environments and pip — dependency management
- Git and GitHub — source control and project hosting

## Project Structure

```text
Laptop-Price-Predictor/
├── .devcontainer/
├── assets/
├── docs/
│   └── images/
│       ├── laptop-price-predictor-poster.jpg
│       ├── model-workflow.svg (legacy overview)
│       ├── ml-workflow.svg
│       ├── system-architecture.svg
│       ├── feature-preprocessing.svg
│       ├── model-performance.svg
│       ├── predictor-preview.svg
│       └── ui-preview.jpg
├── model/
│   ├── data set/
│   │   └── laptop_price.csv
│   ├── Website/
│   │   └── Model/
│   │       ├── app.py
│   │       ├── streamlit_app.py
│   │       ├── predictor.pickle
│   │       ├── predictor_normalized.pickle
│   │       ├── SECURITY.md
│   │       ├── test_security.py
│   │       ├── static/
│   │       └── templates/
│   ├── model building.ipynb
│   ├── normalized_model_training.ipynb
│   └── predictor.pickle
├── Procfile
├── requirements.txt
└── README.md
```

## Requirements

- **Python 3.11 or newer** is recommended for the pinned dependencies in `requirements.txt`.
- `pip`
- Dependencies listed in `requirements.txt`

## Run the Flask Web Application

From the repository root, use Windows PowerShell:

```powershell
cd model\Website\Model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r ..\..\..\requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

For Windows Command Prompt, activate the environment with:

```bat
.venv\Scripts\activate
```

The Flask application loads `predictor_normalized.pickle` from the same directory as `app.py`. Keep the model file alongside the application when running or deploying it.

## Run the Streamlit Application

Open a second terminal from the repository root:

```powershell
cd model\Website\Model
python -m venv .venv-streamlit
.\.venv-streamlit\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r ..\..\..\requirements.txt
streamlit run streamlit_app.py
```

Streamlit prints the local application URL in the terminal when it starts. The Streamlit interface also loads `predictor_normalized.pickle`.

## Train or Inspect the Model

### Original model exploration

The original notebook is `model/model building.ipynb`. It explores the dataset, prepares features, compares regression estimators, and saves the earlier `predictor.pickle` artifact.

```powershell
cd model
python -m pip install jupyter pandas matplotlib seaborn scikit-learn
jupyter notebook "model building.ipynb"
```

### Normalized model used by the applications

The notebook `model/normalized_model_training.ipynb` builds the preprocessing-plus-model pipeline described above and saves the current normalized model to `model/Website/Model/predictor_normalized.pickle`.

```powershell
cd model
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn scipy
jupyter notebook normalized_model_training.ipynb
```

Run all notebook cells to reproduce the evaluation and write the serialized pipeline. This notebook does not overwrite the earlier `model/predictor.pickle` file.

## Security Notes

The Flask application includes several request and input safeguards:

- **CSRF token validation** for prediction form submissions.
- **Per-process rate limiting** for prediction POST requests (30 requests per client within the configured 60-second window).
- **Input allow-lists and numeric range checks** for form values.
- Response security headers, including `X-Content-Type-Options`, `X-Frame-Options`, and a **Content Security Policy**.
- Optional model-artifact integrity validation through the `MODEL_SHA256` environment variable.

The rate limiter is in-process; a multi-worker deployment should use a shared rate-limiting layer, as noted in the Flask source. The model is loaded from a Python **pickle** file. Only load a model artifact from a trusted source because pickle deserialization can execute code. See [`SECURITY.md`](model/Website/Model/SECURITY.md) for additional deployment notes.

To run the Flask security tests, open a terminal in `model/Website/Model` after installing the project requirements and run:

```powershell
python -m unittest test_security.py
```

## Configuration and Limitations

- The output is an **estimate**, not a guaranteed market price, resale value, or retailer quotation.
- The model is trained on the dataset included in this repository and may not represent current product availability or market pricing.
- The Flask application reads the EUR-to-USD conversion rate from `EUR_TO_USD`, defaulting to `1.17`. The Streamlit interface currently uses `1.17` in its source code. This is not a live exchange-rate feed.
- Predictions depend on the feature categories and ranges exposed by the forms. A configuration outside those categories is mapped to supported “Other” values where implemented or cannot be selected in the form.
- Use a Scikit-learn version compatible with the serialized model when loading or retraining the pickle artifact.

## License

See [LICENSE](LICENSE) for the project license.
