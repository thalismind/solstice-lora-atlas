<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Solstice LoRA Atlas

An interactive look at what each LoRA for [Solstice 62M beta](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) changes in
the model: where the weight change sits, how big it is next to the base weights, how many directions it uses, and which
LoRAs point the same way. It covers every adapter in the public `ThalisAI/solstice-*-lora` and `solstice-*-slider`
repos, measured against the d62-1211 teacher, and it can analyse a LoRA you load in the page.

It is a sibling of the [Solstice Embedding Atlas](https://thalismind.github.io/solstice-embedding-atlas/).

## Views

Each view opens with what the data shows; lines marked *Speculative* are guesses about why.

- **Where and how much:** a heatmap of LoRAs by block, by layer type or by every layer. The measure can be the change
  relative to the base weight (`‖ΔW‖ / ‖W‖`, Frobenius), its absolute size, the largest direction relative to the base's
  largest, the effective rank, the share of the change in its top direction, or how much of the input side still lies inside
  the starting `A`. Click a cell for its singular values.
- **Which way:** the matrix of similarities between LoRAs (cosine of the weight change, or overlap of the top-4 output-side
  or input-side singular subspaces), for all layers or one stage or layer type, ordered by group or clustered. Beside it, a
  map of the LoRAs and the mean cosine between groups.
- **One LoRA:** its facts (trigger, rank, alpha, training, drift where its card gives one, link to its page), its change
  across depth against its group, block-by-type grids, singular values, nearest LoRAs, and the phrases its text-reading
  layers respond to.
- **Compare two:** cosine and subspace overlap layer by layer, by stage and by layer type, and which of the two is larger
  where.
- **Text triggers:** how strongly each LoRA's cross-attention key and value changes respond to each LoRA's trigger phrase
  and to 50 ordinary control words.
- **Add a LoRA:** load a LoRA from a public Hugging Face repo, a file URL or a local `.safetensors` file. It is analysed in
  the page (nothing is uploaded) and joins every view as *yours*.

## What is measured

A LoRA adds `ΔW = (alpha / rank) · B · A` to a linear layer, with `A` `[rank, in]` and `B` `[out, rank]`. The full-size
change is never built:

- QR of `B` and of `Aᵀ` gives `ΔW = Qb (s · Rb Raᵀ) Qaᵀ`, and the SVD of the small `rank × rank` middle gives the singular
  values and both sets of singular vectors.
- The Frobenius inner product of two changes comes from the same small factors, so every cosine is exact.
- **Effective rank** is the exponential of the entropy of the squared singular values.
- **Subspace overlap** is the mean squared cosine of the principal angles between top-4 singular subspaces.
- The model has one joined query/key/value layer per self-attention; it is split into its three parts.
- **Text triggers:** cross-attention keys and values are the only adapted layers that read the prompt. Each phrase is
  encoded in the prompt template, its token states go through the model's text norm and projection, and the size of
  `ΔW x` is compared with the size of `W x`. The encoder is
  [Prism 60M](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b), a small stand-in for the model's T5Gemma 2B
  encoder that runs on a CPU.

Two things to keep in mind when reading the numbers:

- **Shared start.** The published LoRAs were trained from the same seed, so each layer's `A` began as the same random
  matrix (the build estimates it as the element-wise median over the set) and `B` began at zero. Output-side directions
  are fully learned. Input-side directions mostly stay inside the shared start, so input-side overlap is high for every
  pair. Elizabeth is the exception: it was trained at rank 128 and cut to rank 32 by SVD, so its input side does not
  start from the shared `A`.
- **Groups differ in how they were trained**, not only in what they draw: most character LoRAs skip the pixel blocks, and
  sliders train without prior preservation.

## Loading your own LoRA

The page reads the safetensors header and the `F32`, `BF16`, `F16` or `F64` tensors, then computes per layer, from the
factors:

- `‖ΔW‖_F` as `scale · sqrt(trace((BᵀB)(AAᵀ)))`;
- the singular values from Householder QR of `B` and `Aᵀ` and a Jacobi SVD of the `rank × rank` middle;
- effective rank and the change relative to the base norm (`base_fro` per layer in `data.json`).

These are exact. Comparison with the published set is an estimate, so the page does not need the published files:

- For every published layer the build stores a sketch `S = R_out · ΔW · R_inᵀ`, 16 × 16, int8, computed as
  `(R_out B)(A R_inᵀ)`. That is 46 KB per LoRA.
- `R_out` and `R_in` come from a small seeded generator written the same way in `build.py` and `lora.js`: the seed is the
  FNV-1a hash of `<module>|<layer type>|out` or `|in`, the stream is mulberry32, and each entry is
  `(u1 + u2 + u3 + u4 − 2) · √3` with four uniforms (unit variance, close to Gaussian, and exact in floating point up to
  the last product, so both languages produce the same float32 values).
- The page sketches the loaded LoRA the same way. The cosine of two sketches estimates the cosine of the two changes;
  layers are combined with the exact norms.
- **How close it is**, checked by the build on the 125 published LoRAs: the estimated whole-LoRA cosine has correlation
  0.976 with the exact one (mean error 0.017, largest 0.097). Single layers are rough (correlation 0.73, mean error 0.09).
  The estimate finds the same nearest LoRA 54% of the time and 70% of the same top five. On the earlier set of 66, a
  24 × 24 sketch gave 0.984 for twice the size.
- The loaded LoRA is placed on the maps by a linear out-of-sample projection onto the published set's principal axes;
  the axes do not move.
- Subspace overlap and the text view need the published factors and are not available for a loaded LoRA.

The LoRA must be for Solstice 62M d62-1211 (beta) in the model's own format: `<module>.A` and `<module>.B` tensors, with `rank`
and `alpha` in the metadata.

The page downloads 24.1 MB of data (`tensors.bin` 24.0 MB, about 18.3 MB gzipped as GitHub Pages serves it; `data.json`
98 KB). Spectra are stored at the largest rank in the set (32) and each LoRA's chart shows its own rank. Measured in desktop Chrome (headless, one run each): a 5.1 MB `.bf16` LoRA from Hugging Face took 0.4 to 0.8 s to fetch
and 0.28 s to parse and analyse; a 9.7 MB fp32 file took 0.2 s to analyse. The `.bf16` file is preferred when a repo has
one; its norms match the fp32 file to 3 digits.

## Files

| file | what |
|---|---|
| `index.html` | the page (inline CSS and JS, Google Fonts only, no other library) |
| `lora.js` | safetensors reader and the in-browser analysis; also runs in Node |
| `data.json` | LoRA facts, layer list with base norms, group statistics, map statistics, tensor index |
| `tensors.bin` | per-layer norms, spectra, pairwise cosines and overlaps, sketches, text responses |
| `build.py` | the offline builder that writes `data.json` and `tensors.bin` |
| `tests/` | checks that `lora.js` and `build.py` agree |
| `favicon.svg`, `.nojekyll` | tab icon; serve the files as they are |

All URLs are relative, so the page works from any path, including `https://<user>.github.io/<repo>/`.

## Run locally

    python3 -m http.server 8000
    # open http://localhost:8000/

`fetch()` does not work from `file://`, so open the page through a local server.

## Rebuild when LoRAs are published

    pip install torch numpy scipy safetensors huggingface_hub transformers
    python build.py --cache /path/to/cache

The builder lists the public repos, so a new `solstice-<name>-lora` or `-slider` repo is picked up by itself. It downloads
each fp32 adapter at the top level of each repo, the d62-1211 teacher and Prism 60M into `--cache` (about 1.1 GB), and
takes about half a minute on a CPU after that. No token is read.

- `--clones DIR` uses local clones named like the repos when a file's sha256 matches the published one (git-LFS pointer
  files are skipped).
- `--teacher FILE` uses a local `teacher.safetensors`.
- `--no-text` leaves out the text part, and then `transformers` is not needed.
- Groups follow the Solstice collection: add a new repo's short name to `GROUPS` in `build.py`. A repo that is not listed
  falls back to its card tags, then to *styles*.

After a rebuild, check that the browser side still agrees with the builder (needs Node):

    python tests/test_parity.py /path/to/witch-hat.safetensors witch-hat --bf16 /path/to/witch-hat.bf16.safetensors

It compares the seeded projections bit for bit, and the norms, spectra, effective ranks and int8 sketches within rounding.
The findings at the top of each view are written around numbers the page computes from the data, but the sentences
themselves are fixed: reread them after a rebuild that changes the picture.

## Publishing on GitHub Pages

The repo is set up for **deploy from a branch**, so it needs no workflow:

    gh repo create <owner>/solstice-lora-atlas --public --source . --remote origin --push
    gh api -X POST repos/<owner>/solstice-lora-atlas/pages -f 'source[branch]=main' -f 'source[path]=/'

The page appears at `https://<owner>.github.io/solstice-lora-atlas/` a minute or so later.

## License

Apache-2.0, see [LICENSE](LICENSE).
