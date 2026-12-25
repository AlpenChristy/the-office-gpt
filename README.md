# The Office GPT Study

A small PyTorch learning project by Alpen Christy, following Andrej Karpathy's
[Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY). It trains a
character-level **bigram baseline** and a **causal Transformer** on dialogue
from *The Office*. The
notebook also walks through causal averaging and a single self-attention head
on toy tensors.

## Run it

Open `the_office_gpt.ipynb` in Colab and run the cells in order. The notebook
trains the Transformer in two 2,000-step phases and compares three samples
each at temperatures `0.5` and `0.7` using the same weights. The saved run
finished at a sampled validation loss of **1.6288**.

For the standalone script:

```bash
python -m pip install -r requirements.txt
python the_office_gpt.py
```

The default script run loads the dataset from Hugging Face and trains the
bigram baseline for 10,000 updates. It
reports validation loss and a final sampled test loss, and prints 500 generated
characters. To try it quickly or supply a prefix:

```bash
python the_office_gpt.py --steps 100 --max-new-tokens 120 --prompt "Jim: "
```

To run the Transformer from the command line:

```bash
python the_office_gpt.py --model transformer --device cuda --prompt "Jim: " --temperature 0.7
```

The Transformer CLI defaults to 4,000 updates in a single training run. Omit
`--device cuda` to run on CPU, or add `--steps 100` for a shorter run.

To use locally prepared text, put UTF-8 `train.txt`, `val.txt`, and `test.txt`
inside a folder and pass `--data-dir` with that folder's path. Run
`python the_office_gpt.py --help` for more options.

## Example output

### Bigram baseline

Actual excerpt from the original notebook after 10,000 updates:

```text
Ye cckem deshayo%($cap;g han ir.
Pave TI'st s ckntht?
Aitat St vair m be Ye gif Yoofistolyoug onch, t'thtt Thevellelom: w wal prereache'Ke qut'se Tily: mepr?
```

The original run reported an initial batch loss of **4.9260** and a final
training batch loss of **2.3951** on different batches. A full CPU run of the
refined script with PyTorch 2.7.1 took sampled validation loss from **5.0073**
to **2.4961** and finished at **2.4785** sampled test loss.

The bigram generates word-like fragments because each prediction sees a single
previous character. The Transformer uses up to 128 characters of context by default. The self-attention section shows how to combine information
from earlier positions in a sequence.

### Transformer

This sample came from the notebook after 4,000 training updates, with the
prompt `Jim: ` and a sampling temperature of `0.5`. The sampled validation
loss at the end of training was **1.6288**.

```text
Jim: I don't do here a the were are that there can the the at that want out as a looke to that pust the be to can my and to signer. I wask a who do the dreate of of the was and you this folly do so you say. [to head a the don't a bout to do the that t do
```

## Data

The project uses the train, validation, and test splits from
[jxm/the_office_lines](https://huggingface.co/datasets/jxm/the_office_lines).
The loader orders rows by dialogue ID within each split, filters deleted
lines, and formats the text as `Speaker: line`. The repository bundle
contains the code and a generated sample. The dialogue files are fetched
at runtime or supplied locally.
