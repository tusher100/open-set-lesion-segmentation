# %% [markdown]
# # Paper 4 - notebook 10: phone export (TFLite) and does rejection survive quantisation?
# Exports the deployed pair to TFLite with onnx2tf (same tool chain as Paper 1):
# - segmenter: FastViT-T8, draem2 recipe, leaf-miner split, seed 0 (reparameterised), 1024 x 512, FP32 / FP16 / INT8 (calibrated on training leaves)
# - lesion-novelty model: DINOv2 ViT-S/14 patch features, 448 x 224, FP32 / FP16 (its LayerNorm SQRT blocks full INT8 in onnx2tf)
# Then scores the leaf-miner test set with each phone version, so the paper can report rejection quality before and after
# quantisation (known lesion mIoU, AUPRC of energy+pooling and fusion+pooling). The .tflite files go to the phone benchmark.
#
# **Settings:** CPU is enough (GPU optional), Internet ON (pip install onnx2tf). Inputs: outputs of `p4_00_data_setup` and `p4_03_g2b`. About 1 h.

# %%
import subprocess, sys
# onnx2tf needs a newer numpy/TensorFlow than the Kaggle image, so the export runs in its own environment (uv venv)
VENV = '/kaggle/tmp/p4venv'
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); print(cmd[:90], '->', r.returncode, r.stderr[-800:] if r.returncode else '')
sh(f'{sys.executable} -m pip install -q uv')
sh(f'{sys.executable} -m uv venv --python 3.12 {VENV} || {sys.executable} -m uv venv {VENV}')
sh(f'{sys.executable} -m uv pip install --python {VENV}/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu')
sh(f'{sys.executable} -m uv pip install --python {VENV}/bin/python timm onnx2tf==2.6.9 onnx onnxsim onnx_graphsurgeon sng4onnx ai-edge-litert tf_keras tensorflow psutil opencv-python-headless pandas scikit-learn pillow onnxscript')
print(subprocess.run([f'{VENV}/bin/python', '-c', 'import onnx2tf, tensorflow, torch, timm; print(onnx2tf.__version__, tensorflow.__version__, torch.__version__, timm.__version__)'], capture_output=True, text=True).stdout)

# %%
#WRITEFILE p4_10_job.py

# %%
# runs in the export environment
p = subprocess.Popen([VENV + '/bin/python', '-u', '/kaggle/working/p4_10_job.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'it/s' not in line and 'oneDNN' not in line: print(line, end='')
p.wait(); print('exit code', p.returncode)
