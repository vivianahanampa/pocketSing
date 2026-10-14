"""Early stopping for the 2,000-epoch Uni-Sign run on PUCP-132 with PocketSign's own rule (Viviana, 2026-09-30):
stop once the 80-epoch moving average of validation accuracy has not improved for 800 epochs (final-code/train.py:
MetricCustom(window_size=80), best starts at -1, counter resets on a strict improvement, stop at counter >= 800).
The reported checkpoint is unchanged: the epoch with the minimum 80-epoch moving average of validation loss.
Reads Results/unisign_combined132_2000ep/log.txt every 2 minutes; when the rule fires it stops the run's process group and
writes Results/unisign_combined132_2000ep/early_stop.json with the readout under every checkpoint rule.
usage: python scripts/unisign_early_stop.py <pgid>"""
import json, os, signal, sys, time
from collections import deque
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUN = f"{ROOT}/Results/unisign_combined132_2000ep"; LAUNCH = f"{ROOT}/Results/logs/launcher.log"
PGID = int(sys.argv[1]); WINDOW, PATIENCE, EPOCHS = 80, 800, 2000

def log(msg):
    with open(LAUNCH, "a") as f: f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] unisign early stop: {msg}\n")

def epochs():
    try: return [json.loads(l) for l in open(f"{RUN}/log.txt") if '"epoch"' in l]
    except FileNotFoundError: return []

def rule(L):
    """Replays PocketSign's stopping rule; returns the epoch index where it fires, or None."""
    acc, best, wait = deque(maxlen=WINDOW), -1.0, 0
    for i, x in enumerate(L):
        acc.append(x["dev_top1_acc_pi"]); ma = sum(acc) / len(acc)
        if ma > best: best, wait = ma, 0
        else: wait += 1
        if wait >= PATIENCE: return i
    return None

def readout(L):
    loss = deque(maxlen=WINDOW); ma = []
    for x in L: loss.append(x["dev_loss"]); ma.append(sum(loss) / len(loss))
    pick = lambda i, why: {"epoch": L[i]["epoch"], "rule": why, "test_top1": L[i]["test_top1_acc_pi"], "test_top1_per_class": L[i]["test_top1_acc_pc"], "dev_loss": L[i]["dev_loss"], "dev_top1": L[i]["dev_top1_acc_pi"]}
    i_ma = min(range(len(L)), key=lambda i: ma[i]); i_loss = min(range(len(L)), key=lambda i: L[i]["dev_loss"])
    i_acc = max(range(len(L)), key=lambda i: L[i]["dev_top1_acc_pi"])  # first epoch with the best dev accuracy = saved best_checkpoint.pth
    return {"paper_rule_min_80ep_ma_dev_loss": pick(i_ma, "min 80-epoch MA of dev loss"), "single_epoch_min_dev_loss": pick(i_loss, "min dev loss"),
            "best_dev_acc": pick(i_acc, "best dev accuracy (saved checkpoint)"), "last_epoch": pick(len(L) - 1, "last epoch"), "epochs_run": len(L)}

def alive():
    try: os.killpg(PGID, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True

if len(sys.argv) > 2 and sys.argv[2] == "--dry":  # check the rule on the current log without stopping anything
    L = epochs(); print("epochs logged:", len(L), "| rule fires at:", rule(L), "| alive:", alive()); print(json.dumps(readout(L), indent=1)); sys.exit()
log(f"watching pgid {PGID} (rule: 80-epoch MA of dev accuracy, patience {PATIENCE})")
while True:
    L = epochs(); stop = rule(L)
    if stop is not None or len(L) >= EPOCHS or not alive():
        if stop is not None:
            try: os.killpg(PGID, signal.SIGTERM); time.sleep(30); os.killpg(PGID, signal.SIGKILL)
            except ProcessLookupError: pass
            L = L[:stop + 1]; why = f"rule fired at epoch {L[-1]['epoch']}"
        elif len(L) >= EPOCHS: why = "completed 2,000 epochs"
        else: why = f"run ended by itself after {len(L)} epochs (not by the rule)"
        R = {"why": why, **readout(L)}
        json.dump(R, open(f"{RUN}/early_stop.json", "w"), indent=1)
        log(f"{why}; paper rule -> epoch {R['paper_rule_min_80ep_ma_dev_loss']['epoch']}, test top-1 {R['paper_rule_min_80ep_ma_dev_loss']['test_top1']:.2f}")
        break
    time.sleep(120)
