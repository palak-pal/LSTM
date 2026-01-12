## LSTM Text Generation Task

This project implements a simple LSTM-based text generator trained on a plain-text corpus (e.g., Shakespeare).

### 1. Dataset

You can use any large public-domain text file. Two common options:

- **Project Gutenberg Shakespeare**: Download the complete works as plain text from Project Gutenberg (search for “Shakespeare complete works plain text”) and save it as `shakespeare.txt` in this folder.
- **Kaggle datasets**: For example, download a Shakespeare text dataset from Kaggle, extract the `.txt` file, and place it in this folder as `shakespeare.txt`.

Update the `DATA_PATH` in `lstm_text_generation.py` if you use a different filename.

### 2. Setup

Create a virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
```

Place your text file (e.g., `shakespeare.txt`) in the project root: `C:\Palak\task\LSTM\`.

### 3. Training the Model

Run:

```bash
python lstm_text_generation.py --mode train --data_path shakespeare.txt
```

Key optional arguments:

- `--seq_length 40` : sequence length (number of tokens per input).
- `--step 3` : step size when sliding the window over text.
- `--embedding_dim 128` : embedding size.
- `--lstm_units 256` : number of LSTM units.
- `--num_lstm_layers 1` : depth of the LSTM stack.

Weights and tokenizer will be saved under the `models` directory by default.

### 4. Generating Text

After training, generate text with:

```bash
python lstm_text_generation.py --mode generate --seed "to be, or not to be" --gen_length 400
```

You can control randomness with:

- `--temperature 0.5` : lower is more conservative, higher is more creative.

### 5. Notes for the Interview

- The script is organized into:
  - **Data preprocessing** (cleaning, tokenization, sequence generation).
  - **Model creation & training** (LSTM with embedding + callbacks).
  - **Text generation** (iterative next-token prediction).
- You can adjust sequence length and LSTM depth via CLI flags and briefly inspect how they affect generated text coherence and diversity.


