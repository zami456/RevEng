# RevEng

A mechanistic reverse-engineering study of a tiny attention-only transformer that counts unique tokens.

The analysis explains how a **2-layer, 4-head-per-layer transformer** with only **9,600 parameters** solves the *Count Unique Tokens* puzzle with 100% accuracy. The model has `d_model=32`, `d_head=8`, no MLPs, no LayerNorm, and no positional embeddings.

## The puzzle

Given an input of the form:

```text
[BOS, t1, t2, ..., t10, ANS]
```

where each `ti` is one of the symbols `a`–`j`, the model predicts `#k` at `ANS`, where `k` is the number of distinct symbols in the sequence.

The model analyzed here is [`andyrdt/05_2026_puzzle_1`](https://huggingface.co/andyrdt/05_2026_puzzle_1), from the May 2026 Monthly Algorithmic Challenge.

## Main result

The model represents the answer as movement along a single residual-stream direction **d**:

- Layer 0 creates presence information: “has this symbol appeared?”
- Layer 1 converts those presence signals into approximately one count unit per distinct symbol.
- The unembedding reads the resulting position along **d** and selects the corresponding count token.

The layer-1 heads divide the symbols into groups:

| Head | Symbols | Role |
| --- | --- | --- |
| L1H0 | `b` | Presence switch |
| L1H1 | `f` | Presence switch |
| L1H2 | `a d g h` | Copies a running presence tally |
| L1H3 | `c e i j` | Counts symbols by shifting attention away from a sink |

Layer 0 supplies the information needed by the layer-1 heads. Its four heads flag symbol presence at input positions and at `ANS`; activation and path patching show that these flags reach the count primarily through the query of L1H3.

## Notebook

The complete analysis is in [`count_unique_tokens_writeup.ipynb`](./count_unique_tokens_writeup.ipynb). It covers:

1. The count direction **d** and the linear readout at `ANS`.
2. Direct contributions from each layer-1 head.
3. Activation patching and path patching between layers.
4. Layer-0 presence flags and query/key geometry.
5. How each layer-1 head turns presence information into count steps.
6. Causal steering experiments along **d** and a control direction.

The notebook uses a single dataset of 5,000 random inputs and runs on CPU in roughly one minute.

## Reproducing the analysis

1. Clone the repository and launch Jupyter:

   ```bash
   git clone https://github.com/zami456/RevEng.git
   cd RevEng
   jupyter notebook count_unique_tokens_writeup.ipynb
   ```

2. Run the cells from top to bottom.

The notebook downloads the puzzle model and configuration from Hugging Face. Its setup cell installs the required packages when `nnsight` is not already available:

- `einops`
- `nnsight==0.6.3`
- `huggingface_hub`
- `matplotlib`
- `numpy`, `pandas`, and `torch`

## Repository structure

```text
.
├── count_unique_tokens_writeup.ipynb  # Full reverse-engineering analysis
└── README.md                          # Project overview
```

## License

No license has been specified yet.
