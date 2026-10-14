# Laptop timing for the PocketSign paper (Table 5)

This folder times the seven models of Table 5 on **your** computer and writes one results file.
Nothing is uploaded anywhere; the only thing to do at the end is send back the file `results_<computer-name>.json`.

What it measures (the paper's protocol): one sign prediction (one clip), 30 warm-up runs, then 300 timed runs, median,
CPU on one thread; on a GPU, with synchronisation. Uni-Sign is checked to predict the right word ("terminar").
It runs on the CPU and, if the computer has one, on the GPU (Apple GPU on a Mac, NVIDIA GPU on Windows/Linux).

## What this fills in the paper (the violet items that need a laptop)

| In the paper | Filled by |
|---|---|
| Table 5, **Laptop GPU** and **Laptop CPU** columns, all seven models (Encoder only, PocketSign, SiLT\*, SPOTER\*, GCN-BERT\*, Pose-TGCN\*, Uni-Sign_CSL). SiLT\*, SPOTER\* and Uni-Sign are empty today. | the times in `results_<computer>.json` |
| Section 5.3 (iii), the sentence naming the laptop's GPU and CPU | the `machine` part of the same file (CPU name, GPU name, RAM, model) |

- **One laptop gives the whole column**, so all seven models are timed on the same machine. A laptop with an **NVIDIA GPU** fills both columns. A Mac or a laptop without an NVIDIA GPU fills only the CPU column; the Apple GPU (`mps`) result is recorded but is not the paper's "GPU" column.
- The other violet items (more seeds, the MSASL100 baselines, Uni-Sign's 20-epoch runs) are training runs on the lab server. Nothing else needs to run on a laptop.

**Time needed:** about 10 minutes to set up, then 30 to 90 minutes of running (most of it is Uni-Sign, which takes
seconds per prediction). **Disk:** about 5 GB free (2.3 GB package + Python packages). **Memory:** 8 GB RAM or more.

---

## Before you start (both Mac and PC)

- Plug the laptop into the **charger** (on battery the computer slows itself down and the times are wrong).
- **Close other apps** (browser, Zoom, Dropbox sync...) and do not use the computer while the timing runs.

---

## A. On a Mac

1. **Unzip** `laptop_bench.zip` (double-click it). You get a folder `laptop_bench`, e.g. in `Downloads`.
2. **Open Terminal**: press `Cmd + Space`, type `Terminal`, press Enter.
3. **Check Python 3.12.** Type:
   ```
   python3.12 --version
   ```
   If it says `Python 3.12.x`, go to step 4. If it says "command not found", install it: go to
   https://www.python.org/downloads/macos/ , download the **Python 3.12** "macOS 64-bit universal2 installer",
   open it and click through. Close and reopen Terminal, then try `python3.12 --version` again.
   (Use 3.12, not 3.13: some packages do not install on 3.13 yet.)
4. **Go into the folder** (adjust the path if you unzipped it somewhere else):
   ```
   cd ~/Downloads/laptop_bench
   ```
5. **Create a private Python environment and install the packages** (2 to 5 minutes, needs internet):
   ```
   python3.12 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   After `source ...` the prompt starts with `(venv)`. If you close Terminal, repeat steps 4 and the `source` line.
6. **Quick test** (about 3 minutes):
   ```
   python time_laptop.py --quick
   ```
   It should print a time for every model, say `predicts 'terminar' (expected 'terminar')`, and end with `Done.`
   (A line saying a model FAILED on `mps`, the Apple GPU, is acceptable; it is recorded. A failure on `cpu` is not:
   send us the screen output.)
7. **Full run** (30 to 90 minutes). `caffeinate` keeps the Mac awake; do not close the lid:
   ```
   caffeinate -i python time_laptop.py
   ```
8. **Send back** the file it names at the end, `results_<your-computer>.json` (in the `laptop_bench` folder).
   Not the `_quick` one.

---

## B. On a Windows or Linux laptop (with or without an NVIDIA GPU)

1. **Unzip** `laptop_bench.zip`.
2. **Install Python 3.12** from https://www.python.org/downloads/ (Windows: tick **"Add python.exe to PATH"** in the
   installer). Linux: use your package manager or python.org.
3. **Open a terminal** (Windows: press the Windows key, type `cmd`, Enter) and go into the folder, e.g.
   ```
   cd Downloads\laptop_bench          (Windows)
   cd ~/Downloads/laptop_bench        (Linux)
   ```
4. **Create the environment:**
   ```
   python -m venv venv
   venv\Scripts\activate              (Windows)
   source venv/bin/activate           (Linux)
   pip install --upgrade pip
   ```
5. **Install PyTorch**, choosing ONE line:
   - with an **NVIDIA GPU**: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
   - **without** an NVIDIA GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

   then the rest:
   ```
   pip install -r requirements.txt
   ```
6. **Power settings (Windows):** plugged in, power mode **"Best performance"** (Settings > System > Power).
7. **Quick test:** `python time_laptop.py --quick` (same checks as on the Mac; it should list `cuda` if the NVIDIA GPU
   is seen).
8. **Full run:** `python time_laptop.py` (30 to 90 minutes; keep the laptop awake and plugged in).
9. **Send back** `results_<computer>.json`.

---

## If something goes wrong

| Problem | What to do |
|---|---|
| `pip install` fails on `tokenizers` or `sentencepiece` | You are probably on Python 3.13; install 3.12 and redo from the `venv` step. |
| `No module named ...` | The environment is not active: run the `source venv/bin/activate` (or `venv\Scripts\activate`) line again. |
| A model FAILED on `mps` or `cuda` | Fine, it is written in the results file. Only `cpu` must work. |
| `Killed` or the computer freezes during Uni-Sign | Not enough free memory: close every other app and run again. To at least get the small models: `python time_laptop.py --skip-unisign`. |
| It seems stuck at Uni-Sign | It is not: each Uni-Sign prediction takes 1 to 5 seconds, and it does 330. It prints progress every 50 runs. |

## What is in this folder

| Item | What it is |
|---|---|
| `time_laptop.py` | the timing script |
| `pose_models/` | PocketSign, Encoder only, SiLT*, SPOTER*, GCN-BERT*, Pose-TGCN* (the trained WLASL100 models, TorchScript) |
| `unisign/` | Uni-Sign_CSL fine-tuned on PUCP-132: its code, pose weights and mT5 language model (2.3 GB) |
| `inputs/` | the test clip used for Uni-Sign (keypoints of the sign TERMINAR) and its expected output |
| `CLAUDE_PROMPT.md` | text to paste into Claude Code if you want Claude to do all the steps for you |
