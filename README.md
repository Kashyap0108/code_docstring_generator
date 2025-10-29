# 🤖 Specialized Code Documentation Bot

This project is a Streamlit web application that uses a fine-tuned **CodeLlama-7b** model to automatically generate specialized, NumPy-style docstrings for Python functions.

The project is divided into two main parts:

1.  **`Project_code_doc_generator.ipynb`**: A Google Colab notebook that handles data extraction (from the Pandas library), model fine-tuning (using QLoRA), and merging.
2.  **`app.py`**: A Streamlit application that serves the fine-tuned model for interactive use.

## ✨ Features

  * **Custom Fine-Tuned Model**: The model is fine-tuned on docstrings from the `pandas` library, making it specialized for generating detailed, NumPy-style documentation.
  * **Interactive Web UI**: Uses Streamlit to provide a simple interface for pasting Python code and receiving a generated docstring.
  * **Smart Insertion**: The app not only generates the docstring but also intelligently inserts it into the correct position in the original function, replacing any existing simple docstrings.
  * **Efficient Inference**: Uses 4-bit quantization (`BitsAndBytesConfig`) to run the 7B parameter model efficiently, with support for GPU (with CPU offloading) or CPU-only modes.

## 🛠️ Tech Stack

  * **Frontend**: Streamlit
  * **ML/Backend**: PyTorch, Hugging Face `transformers`
  * **Model**: `codellama/CodeLlama-7b-Instruct-hf`
  * **Fine-Tuning**: PEFT (LoRA), TRL (`SFTTrainer`), BitsAndBytes (QLoRA)
  * **Data Processing**: Python `ast` (Abstract Syntax Tree) module, Hugging Face `datasets`

## 🚀 How to Run the Streamlit App

These instructions are for running the final `app.py` application *after* you have trained and saved the model.

### 1\. Prerequisites

  * Python 3.8+
  * Access to a GPU is highly recommended for reasonable performance, but the app includes a (very slow) CPU-only fallback.

### 2\. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-name>
```

### 3\. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

### 4\. Install Requirements

Create a `requirements.txt` file with the following content:

```
streamlit
torch
transformers
bitsandbytes
accelerate # Required for device_map="auto"
```

Then, install them:

```bash
pip install -r requirements.txt
```

### 5\. Add the Fine-Tuned Model

The `app.py` script expects the fine-tuned model to be in a folder named `codellama-7b-docstring-merged` in the root directory.

You must first run the `Project_code_doc_generator.ipynb` notebook to generate this folder (see section below). Once generated, place the entire folder in the project's root:

```
.
├── app.py
├── codellama-7b-docstring-merged/  <-- ⭐️ ADD YOUR MODEL HERE
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   └── ... (other model files)
├── Project_code_doc_generator.ipynb
├── README.md
└── requirements.txt
```

### 6\. Run the App

```bash
streamlit run app.py
```

This will start the Streamlit server and open the application in your browser.

-----

## 🏋️ How the Model was Trained

The model was fine-tuned in the `Project_code_doc_generator.ipynb` notebook. This process, known as **QLoRA** (Quantized Low-Rank Adaptation), allows for efficient fine-tuning of large models on consumer hardware.

The pipeline works as follows:

1.  **Data Extraction**: The notebook clones the [Pandas](https://github.com/pandas-dev/pandas) repository. It then uses Python's `ast` (Abstract Syntax Tree) module to parse the `pandas/core/frame.py` file. It iterates through the file, extracting all function definitions and their corresponding docstrings, saving them as `(function_code, docstring)` pairs.

2.  **Data Formatting**: Each pair is formatted into the CodeLlama-Instruct prompt template. This teaches the model to follow instructions.

    ````
    <s>[INST] Generate a NumPy-style docstring for the following Python function:

    ```python
    {function_code}
    ``` [/INST] 

    {docstring}
    </s>
    ````

3.  **Model Loading**: The base model (`codellama/CodeLlama-7b-Instruct-hf`) is loaded in 4-bit precision using `BitsAndBytesConfig`.

4.  **LoRA Fine-Tuning**: Using `peft` and `trl`'s `SFTTrainer`, the quantized model is fine-tuned on the formatted dataset for one epoch. This creates a small "adapter" model (`my-docstring-adapter`) that contains only the *changes* to the original model.

5.  **Merging & Saving**: The notebook then merges the adapter weights back into the original base model and saves the complete, fine-tuned model as `codellama-7b-docstring-merged`. This merged folder is what `app.py` uses for inference.