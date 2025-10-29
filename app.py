import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import gc

# --- Configuration ---
MODEL_PATH = "./codellama-7b-docstring-merged"
MAX_NEW_TOKENS = 350

# --- Model Loading (Cached) ---
@st.cache_resource
def load_model_and_tokenizer():
    """Loads the quantized model safely with auto CPU/GPU detection."""
    print(f"Loading model from: {MODEL_PATH}...")

    # Configure quantization (works even on CPU)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    # Detect device availability
    if torch.cuda.is_available():
        print("✅ GPU detected — using CUDA with CPU offloading.")
        max_memory = {
            0: "6GiB",     # Adjust if your GPU has more/less VRAM
            "cpu": "24GiB"
        }
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            offload_folder="./offload_dir",
            max_memory=max_memory,
            trust_remote_code=True
        )

    else:
        print("⚙️ No GPU found — using CPU-only mode. This will be slower.")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map={"": "cpu"},  # Force full CPU placement
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenizer.pad_token = tokenizer.eos_token

    print("Model and tokenizer loaded successfully!")
    return model, tokenizer



# --- Docstring Generation Function ---
def generate_docstring(model, tokenizer, function_code):
    """Generates a docstring for the given function code."""

    prompt = f"""<s>[INST] Generate a NumPy-style docstring for the following Python function:

```python
{function_code.strip()}
[/INST] """
    # Tokenize and send to model device
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )

    # Decode
    response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    completion = response_text.split("[/INST]")[-1].strip()

    # Cleanup formatting
    if completion.startswith("```python"):
        completion = completion[len("```python"):].strip()
    if completion.endswith("```"):
        completion = completion[:-len("```")].strip()

    # Ensure proper docstring quotes
    if not completion.startswith('"""') and not completion.startswith("'''"):
        completion = '"""\n' + completion
    if not completion.endswith('"""') and not completion.endswith("'''"):
        completion = completion + '\n"""'

    # Cleanup memory
    del inputs, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return completion


# --- Helper Function ---
# --- Helper to Insert Docstring ---
def insert_docstring_into_function(function_code, docstring):
    """Attempts to intelligently insert the generated docstring."""
    lines = function_code.strip().split('\n')
    if not lines:
        return function_code # Should not happen

    # Find the end of the function signature (the line with ':')
    signature_end_line_index = -1
    for i, line in enumerate(lines):
        if line.strip().endswith(':'):
            signature_end_line_index = i
            break

    if signature_end_line_index == -1:
        # Could not find the end of the signature, return original code
        # Or handle multi-line signatures more robustly if needed
        print("Warning: Could not reliably find the end of the function signature.")
        return function_code 

    # Extract the signature lines
    signature_lines = lines[:signature_end_line_index + 1]
    
    # Determine the indentation for the docstring and body
    # Usually based on the indentation of the first line *after* the signature
    indentation = "    " # Default to 4 spaces
    if len(lines) > signature_end_line_index + 1:
        next_line = lines[signature_end_line_index + 1]
        line_stripped = next_line.lstrip()
        # Check if the next line is actually code (not just whitespace)
        if line_stripped:
            indentation = next_line[:len(next_line) - len(line_stripped)]
        # If the next line is blank, look further or stick to default
        # (More robust check might be needed for complex cases)

    # Format the new docstring with the correct indentation
    # Ensure the docstring itself is properly enclosed in triple quotes
    docstring_cleaned = docstring.strip()
    if not docstring_cleaned.startswith('"""') and not docstring_cleaned.startswith("'''"):
        docstring_cleaned = '"""\n' + docstring_cleaned
    if not docstring_cleaned.endswith('"""') and not docstring_cleaned.endswith("'''"):
        docstring_cleaned = docstring_cleaned + '\n"""'

    docstring_lines_cleaned = docstring_cleaned.split('\n')
    indented_docstring = '\n'.join([f"{indentation}{line}" for line in docstring_lines_cleaned])

    # Find the start of the original function body (code after signature/old docstring)
    body_start_index = signature_end_line_index + 1
    # Skip existing docstring if present immediately after signature
    if len(lines) > body_start_index:
        first_body_line = lines[body_start_index].strip()
        if first_body_line.startswith('"""') or first_body_line.startswith("'''"):
            # Simple check: assumes single or multi-line docstring starts here
            # More robust parsing might be needed for complex existing docstrings
            in_docstring = True
            current_index = body_start_index
            start_quote = '"""' if first_body_line.startswith('"""') else "'''"
            # Handle single-line docstring
            if first_body_line.endswith(start_quote) and len(first_body_line) > len(start_quote):
                 body_start_index += 1
            else: # Multi-line docstring
                while in_docstring and current_index < len(lines):
                     # Check if the closing quote is in the current line (might be partial)
                     if start_quote in lines[current_index] and lines[current_index].strip() != start_quote:
                         # More complex check needed if closing quote isn't the whole line
                         pass # Simple version: assume it ends if quote found after start
                     if lines[current_index].strip().endswith(start_quote) and current_index > body_start_index:
                         in_docstring = False
                     current_index += 1
                body_start_index = current_index

    # Get the rest of the function body lines
    body_lines = lines[body_start_index:]
    
    # Combine signature, new docstring, and body
    full_function = "\n".join(signature_lines) + "\n" + indented_docstring + "\n" + "\n".join(body_lines)
    
    return full_function.strip()


# --- Streamlit App Layout ---
st.set_page_config(layout="wide")
st.title("🤖 Specialized Code Documentation Bot")
st.write("Fine-tuned CodeLlama-7b to generate  docstrings.")

# Load model and tokenizer
with st.spinner("Loading fine-tuned model... (may take a minute)"):
    model, tokenizer = load_model_and_tokenizer()
st.success("Model loaded successfully!")

# User input area
st.subheader("Paste your Python function here:")
code_input = st.text_area(
    "Function Code",
    height=250,
    placeholder="def my_function(param1: int, param2: str) -> bool:\n    # Function logic here\n    pass",
    label_visibility="collapsed",
)

# Generate docstring
if st.button("✨ Generate Docstring"):
    if code_input:
        with st.spinner("Generating..."):
            try:
                generated_docstring = generate_docstring(model, tokenizer, code_input)

                st.subheader("📄 Generated Docstring:")
                st.code(generated_docstring, language="python")

                st.subheader("✅ Function with Docstring:")
                combined_code = insert_docstring_into_function(code_input, generated_docstring)
                st.code(combined_code, language="python")

            except Exception as e:
                st.error(f"An error occurred during generation: {e}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        st.warning("Please paste a Python function above.")
