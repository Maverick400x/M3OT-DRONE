r"""
Email notifications for fusion training runs (one thread per run, every epoch as a reply) (run in a SECOND PowerShell window).

Watches <WORK>\runs_fusion\<run>\results.csv every few minutes and sends one email per run when:
  * COMPLETED      - all epochs done
  * EARLY STOPPED  - no improvement for `patience` epochs
  * STOPPED        - results.csv not updated for --stale minutes (crash / sleep / power cut)
The email has the best epoch, P / R / F1 / mAP50 / mAP50-95 and results.csv attached.

Sender: a Gmail account with an App Password (Google Account -> Security -> 2-Step Verification ->
App passwords). The password is read from $env:RA3_MAIL_PW (or asked) and never saved to disk.

Run:
  C:\ra3env\Scripts\python.exe notify_when_done.py d2_c2former_P3-P4
  C:\ra3env\Scripts\python.exe notify_when_done.py d2_c2former_P3-P4 d2_add d1_c2former_P3-P4 d1_add
Options: --to you@x.com  --sender you@gmail.com  --every 5 (min)  --stale 30 (min)  --no-test
         --epoch-mail 1  (email after every epoch; 10 = every 10 epochs)
"""
import argparse
import getpass
import json
import os
import smtplib
import ssl
import time
from datetime import datetime
from email.message import EmailMessage
from email.utils import make_msgid

import pandas as pd

from config import WORK

RUNS = WORK / "runs_fusion"


def read_args(rd):
    d = {}
    f = rd / "args.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
    return d


def status(rd, stale_min):
    """-> (state, info dict) ; state in WAITING / RUNNING / COMPLETED / EARLY STOPPED / STOPPED"""
    f = rd / "results.csv"
    if not f.exists():
        return "WAITING", {}
    try:
        df = pd.read_csv(f)
    except Exception:
        return "RUNNING", {}                     # file being written
    if df.empty:
        return "RUNNING", {}
    df.columns = df.columns.str.strip()
    a = read_args(rd)
    epochs, patience = int(a.get("epochs", 300)), int(a.get("patience", 100))
    fit = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    b = df.loc[fit.idxmax()]
    last, best = int(df["epoch"].iloc[-1]), int(b["epoch"])
    p, r = float(b["metrics/precision(B)"]), float(b["metrics/recall(B)"])
    info = dict(last_epoch=last, epochs=epochs, best_epoch=best, P=100 * p, R=100 * r,
                F1=100 * (2 * p * r / (p + r) if p + r else 0), mAP50=100 * float(b["metrics/mAP50(B)"]),
                mAP50_95=100 * float(b["metrics/mAP50-95(B)"]),
                hours=float(df["time"].iloc[-1]) / 3600 if "time" in df else float("nan"))
    if last >= epochs:
        return "COMPLETED", info
    if last - best >= patience:
        return "EARLY STOPPED", info
    return "RUNNING", info


def send(cfg, subject, body, attach=None, thread=None):
    """thread = dict(root=<Message-ID>, last=<Message-ID>) -> sent as a reply in that thread.
    Returns the new Message-ID (truthy) or None."""
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = cfg.sender, cfg.to, subject
    msg["Message-ID"] = mid = make_msgid(domain="ra3.local")
    if thread and thread.get("root"):
        msg["In-Reply-To"] = thread.get("last") or thread["root"]
        msg["References"] = " ".join(dict.fromkeys([thread["root"], thread.get("last") or thread["root"]]))
    msg.set_content(body)
    if attach is not None and attach.exists():
        msg.add_attachment(attach.read_bytes(), maintype="text", subtype="csv",
                           filename=f"{attach.parent.name}_results.csv")
    for k in range(3):
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=60) as s:
                s.login(cfg.sender, cfg.password)
                s.send_message(msg)
            return mid
        except smtplib.SMTPAuthenticationError as e:
            raise SystemExit(f"Gmail login failed ({e.smtp_code}). Use a 16-letter App Password, "
                             f"not your normal password.")
        except Exception as e:
            print(f"  [!] email failed ({e}); retry {k + 1}/3 in 60 s")
            time.sleep(60)
    return None


def report(run, state, i):
    lines = [f"Run: {run}", f"Status: {state}", f"Finished check: {datetime.now():%d-%m-%Y %H:%M}", ""]
    if i:
        lines += [f"Epochs run: {i['last_epoch']} / {i['epochs']}",
                  f"Best epoch: {i['best_epoch']}",
                  f"Precision: {i['P']:.2f} %", f"Recall: {i['R']:.2f} %", f"F1: {i['F1']:.2f} %",
                  f"mAP50: {i['mAP50']:.2f} %", f"mAP50-95: {i['mAP50_95']:.2f} %",
                  f"Training time: {i['hours']:.1f} h"]
    if state == "STOPPED":
        lines += ["", f"results.csv has not changed for {i.get('idle_min', 0):.0f} min - the run probably "
                      "crashed or the PC slept.", "Continue with the same 07 command plus --resume."]
    else:
        lines += ["", f"Next: C:\\ra3env\\Scripts\\python.exe 08_eval_fusion.py {run}"]
    return "\n".join(lines)


def thread_file(run):
    return RUNS / run / "mail_thread.json"


def thread_subject(run, reply=False):
    return ("Re: " if reply else "") + f"[RA3] {run} training"


def save_thread(run, th):
    thread_file(run).write_text(json.dumps(th))


def get_thread(cfg, run):
    """One email thread per run; the first email starts it, everything else replies to it.
    Stored in <run>/mail_thread.json so a restarted watcher keeps replying in the same thread."""
    f = thread_file(run)
    if f.exists():
        try:
            return json.loads(f.read_text())
        except Exception:
            pass
    body = (f"Training run {run} started / being watched.\n"
            "Every epoch result and the final result will arrive as replies to this email.")
    mid = send(cfg, thread_subject(run), body)
    th = {"root": mid, "last": mid, "sent_epoch": 0}
    if mid:
        save_thread(run, th)
        print(f"  thread started for {run}")
    return th


def epoch_mail(cfg, run, prev, info):
    """Short email with the epochs finished since the last one (plus the best so far)."""
    df = pd.read_csv(RUNS / run / "results.csv")
    df.columns = df.columns.str.strip()
    new = df[df["epoch"] > prev].tail(20)
    r = new.iloc[-1]
    lines = [f"Run: {run}   epoch {int(r['epoch'])}/{info['epochs']}", "",
             "epoch |   P   |   R   | mAP50 | mAP50-95 | box  | cls  | dfl"]
    for _, q in new.iterrows():
        lines.append(f"{int(q['epoch']):5d} | {100*q['metrics/precision(B)']:5.1f} | {100*q['metrics/recall(B)']:5.1f} | "
                     f"{100*q['metrics/mAP50(B)']:5.1f} |  {100*q['metrics/mAP50-95(B)']:5.1f}   | "
                     f"{q['train/box_loss']:.3f}| {q['train/cls_loss']:.3f}| {q['train/dfl_loss']:.3f}")
    lines += ["", f"Best so far: epoch {info['best_epoch']} - mAP50 {info['mAP50']:.2f} %, "
                  f"mAP50-95 {info['mAP50_95']:.2f} %, F1 {info['F1']:.2f} %",
              f"Epochs without improvement: {info['last_epoch'] - info['best_epoch']} (stops at 100)"]
    head = (f"Epoch {int(r['epoch'])}: mAP50 {100*r['metrics/mAP50(B)']:.1f} | "
            f"mAP50-95 {100*r['metrics/mAP50-95(B)']:.1f}  (best {info['mAP50_95']:.1f} @ epoch {info['best_epoch']})")
    th = get_thread(cfg, run)
    mid = send(cfg, thread_subject(run, reply=True), head + "\n\n" + "\n".join(lines), thread=th)
    if mid:
        th["last"] = mid
        save_thread(run, th)
        print(f"  epoch email (reply): {head}")
    return mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sender", default="25071d7801@vnrvjiet.in", help="Gmail / Google Workspace sender")
    ap.add_argument("--to", default="ranganathsrinivasa95@gmail.com", help="address that receives")
    ap.add_argument("--password", default=None, help="App Password (else env RA3_MAIL_PW, else asked)")
    ap.add_argument("--every", type=float, default=5, help="check interval, minutes")
    ap.add_argument("--stale", type=float, default=30, help="minutes without progress = stopped")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--epoch-mail", type=int, default=1,
                    help="email every N epochs as replies in the run's thread (0 = only final email)")
    cfg = ap.parse_args()
    cfg.sender = cfg.sender or os.environ.get("RA3_MAIL") or input("Gmail address (sender): ").strip()
    cfg.to = cfg.to or os.environ.get("RA3_MAIL_TO") or "ranganathsrinivasa95@gmail.com"
    cfg.password = (cfg.password or os.environ.get("RA3_MAIL_PW") or
                    getpass.getpass("Gmail App Password (16 letters, hidden): ")).replace(" ", "")
    print(f"sender: {cfg.sender} -> to: {cfg.to}")

    if not cfg.no_test:
        send(cfg, "[RA3] watcher started", "Watching: " + ", ".join(cfg.runs) +
             "\nEach run gets its own email thread: every epoch and the final result arrive as replies.")
        print("test email sent - check your inbox (and Spam).")

    if cfg.epoch_mail and cfg.every > 1:
        cfg.every = 1                                   # check every minute so no epoch is missed
    sent_ep = {}
    seen = {}                 # run -> (last epoch seen, monotonic time it changed)
    stop_mailed = set()       # runs we already reported as STOPPED (re-armed when they resume)
    pending = list(cfg.runs)
    while pending:
        for run in list(pending):
            state, info = status(RUNS / run, cfg.stale)
            if state == "RUNNING" and info:
                ep_now = info["last_epoch"]
                if seen.get(run, (None,))[0] != ep_now:
                    seen[run] = (ep_now, time.monotonic())
                    if run in stop_mailed:
                        stop_mailed.discard(run)
                        print(f"  {run} is running again")
                idle = (time.monotonic() - seen[run][1]) / 60
                if idle > cfg.stale and run not in stop_mailed:
                    info["idle_min"] = idle
                    state = "STOPPED"
            if cfg.epoch_mail and info and state != "WAITING":
                if run not in sent_ep:
                    sent_ep[run] = get_thread(cfg, run).get("sent_epoch", 0)
                prev = sent_ep[run]
                if info["last_epoch"] >= prev + cfg.epoch_mail:
                    if epoch_mail(cfg, run, prev, info):
                        sent_ep[run] = info["last_epoch"]
                        th = get_thread(cfg, run); th["sent_epoch"] = sent_ep[run]; save_thread(run, th)
            ep = f"epoch {info['last_epoch']}/{info['epochs']}, best {info['best_epoch']} " \
                 f"mAP50-95 {info['mAP50_95']:.2f}%" if info else ""
            print(f"[{datetime.now():%H:%M}] {run}: {state} {ep}")
            if state in ("COMPLETED", "EARLY STOPPED", "STOPPED") and run not in stop_mailed:
                tag = "DONE" if state != "STOPPED" else "STOPPED?"
                head = f"{tag}: {state}" + (f" - best mAP50-95 {info['mAP50_95']:.2f}%" if info else "")
                th = get_thread(cfg, run)
                mid = send(cfg, thread_subject(run, reply=True), head + "\n\n" + report(run, state, info),
                           RUNS / run / "results.csv", thread=th)
                if mid:
                    th["last"] = mid; save_thread(run, th)
                    print(f"  final email (reply): {head}")
                if state == "STOPPED":
                    stop_mailed.add(run)          # keep watching: emails resume if training resumes
                else:
                    pending.remove(run)
        if pending:
            time.sleep(cfg.every * 60)
    print("all runs reported - watcher finished.")


if __name__ == "__main__":
    main()
