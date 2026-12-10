"""Paper 4 phone benchmark (same procedure as Paper 1's phone_bench.py).

Times the Paper 4 phone pipeline on an Android phone over USB with Google's official TFLite benchmark_model tool:
  - p4_seg_fastvit_t8_{float32,float16,integer_quant,full_integer_quant}.tflite   (lesion segmenter, 1024 x 512)
  - p4_dinov2_vits14_{float32,float16}.tflite                                    (lesion-novelty features, 448 x 224)
Each file runs on CPU 4 threads, CPU 1 thread and the phone GPU, 100 timed runs after warm-up, 20 s cool-down between tests.

Setup (once): adb at C:\\platform-tools\\adb.exe, phone with USB debugging on, conda env `tfl` (from Paper 1).
Put the six .tflite files from the Kaggle output of p4_10_export (folder p4-export/phone) into MODEL_DIR below.

    conda activate tfl
    python phone_bench_p4.py check     # phone visible? all model files found?
    python phone_bench_p4.py run       # about 20-30 min, keep the phone unlocked, screen on, not charging

Result: MODEL_DIR\\table_phone_p4.csv  (send this file back)
"""
import os, re, sys, time, subprocess, urllib.request, csv

MODEL_DIR = r"F:\Plant disease\paper4_phone"
ADB = r"C:\platform-tools\adb.exe" if os.name == "nt" else "adb"
BENCH_URL = ("https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/"
             "android_aarch64_benchmark_model")
REMOTE = "/data/local/tmp/p4"
MODELS = ["p4_seg_fastvit_t8_float32.tflite", "p4_seg_fastvit_t8_float16.tflite", "p4_seg_fastvit_t8_integer_quant.tflite",
          "p4_seg_fastvit_t8_full_integer_quant.tflite", "p4_dinov2_vits14_float32.tflite", "p4_dinov2_vits14_float16.tflite"]
RUNS, WARMUP, COOL = 100, 10, 20


def adb(*args, check=True):
    r = subprocess.run([ADB, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"adb {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def phone_info():
    get = lambda p: adb("shell", "getprop", p).strip()
    return dict(model=get("ro.product.model"), soc=get("ro.soc.model") or get("ro.board.platform"),
                android=get("ro.build.version.release"))


def check():
    out = adb("devices")
    devs = [l for l in out.splitlines()[1:] if l.strip()]
    print(out.strip())
    if not devs:
        raise SystemExit("No phone found. Check the cable, set USB mode to 'File transfer', and enable USB debugging.")
    if any("unauthorized" in d for d in devs):
        raise SystemExit("Phone is 'unauthorized': unlock it and tap Allow on the USB debugging prompt.")
    print("phone:", phone_info())
    found = [m for m in MODELS if os.path.exists(os.path.join(MODEL_DIR, m))]
    print(f"models found: {len(found)} / {len(MODELS)} in {MODEL_DIR}")
    for m in MODELS:
        print(("  ok    " if m in found else "  MISSING ") + m)
    return found


def parse(txt):
    avg = re.search(r"Inference \(avg\):\s*([\d.e+]+)", txt)
    if not avg:
        avg = re.search(r"Timings \(microseconds\): count=\d+ first=\d+ curr=\d+ min=\d+ max=\d+ avg=([\d.e+]+)", txt.split("Running benchmark")[-1])
    std = re.search(r"std=(\d+)", txt.split("Running benchmark")[-1])
    mem = re.search(r"Peak memory footprint \(MB\): init=([\d.]+) overall=([\d.]+)", txt)
    gpu = "GPU not applied" if ("Failed to apply GPU delegate" in txt or "failed to delegate" in txt.lower()) else (
        "GPU partially" if re.search(r"\d+ out of \d+ nodes? (?:will be|are) delegated", txt) and "out of" in txt else "")
    return (float(avg.group(1)) / 1000 if avg else None, float(std.group(1)) / 1000 if std else None,
            float(mem.group(2)) if mem else None, gpu)


def run():
    found = check()
    exe = os.path.join(MODEL_DIR, "benchmark_model")
    if not os.path.exists(exe):
        print("downloading benchmark_model ...")
        urllib.request.urlretrieve(BENCH_URL, exe)
    adb("shell", "mkdir", "-p", REMOTE)
    adb("push", exe, f"{REMOTE}/benchmark_model")
    adb("shell", "chmod", "+x", f"{REMOTE}/benchmark_model")
    info = phone_info(); rows = []
    for m in found:
        adb("push", os.path.join(MODEL_DIR, m), f"{REMOTE}/{m}")
        quant = "integer_quant" in m
        for setting, flags in (("CPU 4 threads", ["--num_threads=4"]), ("CPU 1 thread", ["--num_threads=1"]), ("GPU", ["--use_gpu=true"])):
            # INT8 RESIZE_BILINEAR is not supported by XNNPACK: quantised files run on the built-in CPU kernels
            extra = ["--use_xnnpack=false"] if (quant and setting != "GPU") else []
            cmd = [f"{REMOTE}/benchmark_model", f"--graph={REMOTE}/{m}", f"--num_runs={RUNS}", f"--warmup_runs={WARMUP}",
                   "--report_peak_memory_footprint=true", *flags, *extra]
            print(f"{m:48s} {setting:14s} ...", end=" ", flush=True)
            out = adb("shell", " ".join(cmd), check=False)
            ms, sd, mb, note = parse(out)
            if ms is None:
                note = (note or "") + " FAILED: " + (out.strip().splitlines()[-1][:120] if out.strip() else "no output")
            print(f"{ms:.1f} ms" if ms else note)
            rows.append(dict(phone=info["model"], soc=info["soc"], android=info["android"], model=m, setting=setting,
                             latency_ms=round(ms, 2) if ms else "", std_ms=round(sd, 2) if sd else "", peak_mem_MB=mb or "",
                             size_MB=round(os.path.getsize(os.path.join(MODEL_DIR, m)) / 1e6, 2), note=note.strip()))
            time.sleep(COOL)
    out_csv = os.path.join(MODEL_DIR, "table_phone_p4.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nsaved", out_csv)
    adb("shell", "rm", "-rf", REMOTE, check=False)


if __name__ == "__main__":
    {"check": check, "run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "check", check)()
