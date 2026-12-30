<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Solstice LoRA Atlas

An interactive look at what each LoRA for [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) changes in
the model: where the weight change sits, how big it is next to the base weights, how many directions it uses, and which
LoRAs point the same way. It covers every adapter in the public `ThalisAI/solstice-*-lora` and `solstice-*-slider`
repos, for two releases of the model, each measured against its own teacher, and it can analyse a LoRA you load in the
page.

- **Solstice 62M 1.0 (d62-1224)**, the default: the 1.0 file of each LoRA, at the top level of its repo.
- **Solstice 62M beta (d62-1211)**: the beta files, kept in each repo's `d62-1211/` folder (or at the top level of a repo
  that has no 1.0 file yet).

Pick the release with the **Model** menu at the top of the page, as in the
[Solstice Prompt Library](https://thalismind.github.io/solstice-prompt-library/). A LoRA with no 1.0 file yet appears
only under the beta, and the page lists those LoRAs under its title. Numbers from the two releases are not on one scale:
each release has its own base weights, and the 1.0 files ship at a lower rank (below).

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
- **One LoRA:** its facts (trigger, rank and alpha, the rank it was trained at when it was cut, training, drift where
  its card or training record gives one, link to its page), its change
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

Things to keep in mind when reading the numbers:

- **Shared start.** The published LoRAs were trained from the same seed, so each layer's `A` began as the same random
  matrix and `B` began at zero. Output-side directions are fully learned. Input-side directions mostly stay inside the
  shared start, so input-side overlap is high for every pair. For the beta the build estimates that start as the
  element-wise median over the set and shows how much of each input side still lies inside it; Elizabeth is the
  exception there (trained at rank 128 and cut to rank 32 by SVD).
- **Reduced rank (1.0).** Many 1.0 files were trained at rank 16 and then cut by SVD to the rank they ship at
  (mostly 4, 6 or 8, one rank for every layer), so they keep only their strongest directions; the rest ship at rank 16. A cut file no longer shows
  the random start, so the 1.0 view leaves the shared-start measure out; the cut keeps directions inside the span the
  trained `A` had, so input-side overlap still needs the same care. Any rank, and the alpha stored in the file, are
  handled the same way: the scale is always `alpha / rank` from the file's metadata.
- **Groups differ in how they were trained**, not only in what they draw: most character LoRAs skip the pixel blocks, and
  the beta's sliders train without prior preservation.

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
- **How close it is** is checked by the build on each release's published set and shown on the page's Add a LoRA tab.
  For 1.0 the estimated whole-LoRA cosine has correlation 0.975 with the exact one (mean error 0.014, largest 0.077);
  single layers are rough (correlation 0.71, mean error 0.08). The estimate finds the same nearest LoRA 58% of the time
  and 61% of the same top five. The beta's figures are close to these (0.976 overall, 0.73 per layer). On an earlier,
  smaller beta set, a 24 × 24 sketch gave 0.984 for twice the size.
- The loaded LoRA is placed on the maps by a linear out-of-sample projection onto the published set's principal axes;
  the axes do not move.
- Subspace overlap and the text view need the published factors and are not available for a loaded LoRA.

The LoRA should be for the release shown, in the model's own format: `<module>.A` and `<module>.B` tensors, with `rank`
and `alpha` in the metadata; any rank works. Given a Solstice repo, the page takes the top-level file for 1.0 and the file in
`d62-1211/` for the beta when the repo has one. If a file's metadata names another release, the page says so beside the
result.

The page downloads one release at a time:

| release | `tensors.bin` | `data.json` |
|---|---|---|
| 1.0 (d62-1224) | 18.6 MB (14.2 MB gzipped) | 89 KB |
| beta (d62-1211) | 24.0 MB (18.3 MB gzipped) | 97 KB |

GitHub Pages serves them gzipped. Spectra are stored at the largest rank in each release (16 for 1.0, 32 for the beta) and
each LoRA's chart shows its own rank; most of the file is the pairwise cosines and overlaps and the sketches, which
grow with the number of LoRAs. Measured in desktop Chrome (headless, one run each): a 5.1 MB `.bf16` LoRA from Hugging
Face took 0.4 to 0.8 s to fetch and 0.28 s to parse and analyse; a 9.7 MB fp32 file took 0.2 s to analyse. The `.bf16`
file is preferred when a repo has one; its norms match the fp32 file to 3 digits.

## Files

| file | what |
|---|---|
| `index.html` | the page (inline CSS and JS, Google Fonts only, no other library) |
| `lora.js` | safetensors reader and the in-browser analysis; also runs in Node |
| `versions.json` | the releases for the Model menu: id, label, default, build date, LoRA count and data size |
| `data/<release>/data.json` | LoRA facts, layer list with base norms, group statistics, map statistics, tensor index |
| `data/<release>/tensors.bin` | per-layer norms, spectra, pairwise cosines and overlaps, sketches, text responses |
| `build.py` | the offline builder that writes one release's `data.json` and `tensors.bin`, and `versions.json` |
| `tests/` | checks that `lora.js` and `build.py` agree |
| `favicon.svg`, `.nojekyll` | tab icon; serve the files as they are |

All URLs are relative, so the page works from any path, including `https://<user>.github.io/<repo>/`.

Deep links: `#lora=witch-hat`, `#compare=witch-hat,snow-globe`, `#way`, `#text`, `#add`; add `&model=d62-1211` for the
beta (the default release needs no `model`). LoRA ids are the same in both releases, so a link keeps its LoRA when
you switch.

## Run locally

    python3 -m http.server 8000
    # open http://localhost:8000/

`fetch()` does not work from `file://`, so open the page through a local server.

## Rebuild when LoRAs are published

    pip install torch numpy scipy safetensors huggingface_hub transformers
    python build.py --cache /path/to/cache

That one command rebuilds the current release (1.0) from whatever is public when it runs, writes
`data/d62-1224/data.json` and `tensors.bin`, and refreshes `versions.json`. Run it again after any LoRA is published or
re-released: the builder lists the public repos, so a new `solstice-<name>-lora` or `-slider` repo, a new 1.0 file
replacing a beta one, or a retrained file is picked up by itself, and files already in `--cache` are not downloaded
again. A file counts for a release when its safetensors metadata names that release as its base; the builder reads only
the header to decide, and prints the files it leaves out. It downloads the matching fp32 adapters, the release's teacher
and Prism 60M into `--cache`, and takes one to two minutes on a CPU after that. No token is read.

- `--release d62-1211` builds the beta instead (from each repo's `d62-1211/` folder or a top-level beta file). The
  beta data in this repo is the build published with the beta and is kept as it was, with links pointing at the
  `d62-1211/` folders.
- Drift comes from `untriggered_loss_change_pct` in the `train-config.json` beside the file, or else from the card of a
  top-level file.

- `--clones DIR` uses local clones named like the repos when a file's sha256 matches the published one (git-LFS pointer
  files are skipped).
- `--teacher FILE` uses a local `teacher.safetensors` of the release being built.
- `--no-text` leaves out the text part, and then `transformers` is not needed.
- Groups follow the Solstice collection: add a new repo's short name to `GROUPS` in `build.py`. A repo that is not listed
  falls back to its card tags, then to *styles*.

After a rebuild, check that the browser side still agrees with the builder (needs Node):

    python tests/test_parity.py /path/to/witch-hat.safetensors witch-hat --bf16 /path/to/witch-hat.bf16.safetensors
    python tests/test_parity.py /path/to/d62-1211/witch-hat.safetensors witch-hat --model d62-1211

It compares the seeded projections bit for bit, and the norms, spectra, effective ranks and int8 sketches within rounding.
The findings at the top of each view are written around numbers the page computes from the data, but the sentences
themselves are fixed, one set per release (the beta keeps the text it was published with): reread them after a rebuild
that changes the picture.

## Publishing on GitHub Pages

The repo is set up for **deploy from a branch**, so it needs no workflow:

    gh repo create <owner>/solstice-lora-atlas --public --source . --remote origin --push
    gh api -X POST repos/<owner>/solstice-lora-atlas/pages -f 'source[branch]=main' -f 'source[path]=/'

The page appears at `https://<owner>.github.io/solstice-lora-atlas/` a minute or so later.

## License

Apache-2.0, see [LICENSE](LICENSE).
