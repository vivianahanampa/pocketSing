# Browser demo

`site/` is a static page that runs PocketSign in the browser with ONNX Runtime Web (WebAssembly, one thread).
It plays the keypoints of a few test clips, recognises the sign on the visitor's device and colours each keypoint by
its gate weight. No video and no server: only keypoints and the 2.7 MB model are downloaded.

Live version: https://vivianahanampa.github.io/pocketSing/ (published by `.github/workflows/pages.yml`).

## Run locally

```bash
cd demo/site && python -m http.server 8000     # then open http://localhost:8000
```

`http://localhost:8000/?selftest` runs every sample clip and compares the prediction with the PyTorch reference stored
at build time; the result is printed at the bottom of the page (`"ok": true`).

## Rebuild or add a corpus

```bash
python demo/build_demo.py --corpus pucp132 --name "PUCP-132 · Peruvian SL" \
    --checkpoint Results/checkpoints/fo_p132_pocket_s381 \
    --test_hdf5 /path/to/combined132-96-Test.hdf5 \
    --note "132 signs: a studio recording by 50 signers plus clips cut from two continuous corpora. Studio test signers never appear in training."

python demo/build_demo.py --corpus lsa64 --name "LSA64 · Argentinian SL" \
    --checkpoint Results/checkpoints/fo_lsa64_pocket_s382 --test_hdf5 /path/to/LSA64_96-Test.hdf5 \
    --note "64 signs by 10 signers; test signer 10 never appears in training."
```

For each corpus the script

1. runs every test clip through the training code's own test pipeline and the PyTorch model (the accuracy it prints
   must equal `final_metrics.json`),
2. exports the model to `site/models/pocketsign_<corpus>.onnx` (variable clip length, outputs `logits` and `gate`),
3. runs every test clip through a NumPy copy of the page's preprocessing and ONNX Runtime and stops if any top-1
   prediction differs from step 1,
4. writes one clip per sign for 24 randomly chosen signs (fixed seed) to `site/data/<corpus>/`, and adds the corpus
   to the page's list.

The checkpoints are the best seeds of Table 4 (PUCP-132 seed 381, 81.28%; LSA64 seed 382, 99.69%).
