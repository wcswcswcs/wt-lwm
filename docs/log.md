# LeWM / World Tokens Experiment Log

## 2026-05-01 16:01 UTC - Stage A preparation

### Current Goal

Prepare the repository for Stage A: reproduce the original LeWorldModel baseline before implementing WT-LeWM changes.

Stage A target is the original LeWM baseline on PushT:

- no WT tokenizer changes yet;
- use the upstream `JEPA` model as implemented in `jepa.py`;
- train with the original latent prediction + SIGReg objective;
- verify dataset loading, training startup, checkpoint dumping, and evaluation wiring.

### Code Reading Conclusions

Read core files:

- `README.md`
- `train.py`
- `jepa.py`
- `module.py`
- `eval.py`
- `utils.py`
- `config/train/lewm.yaml`
- `config/train/data/pusht.yaml`
- `config/eval/pusht.yaml`

Important implementation conclusions:

- `JEPA.encode()` encodes `info["pixels"]` with a ViT and uses only `output.last_hidden_state[:, 0]`, i.e. the CLS token.
- The original LeWM state is one global latent vector per frame: `emb` with shape `(B, T, D)`.
- The PushT training config uses `history_size=3`, `num_preds=1`, so the dataset returns `num_steps=4`.
- `train.py` builds the loss as:
  - `pred_loss = MSE(pred_emb, target_emb)`;
  - `sigreg_loss = SIGReg(emb.transpose(0, 1))`;
  - `loss = pred_loss + 0.09 * sigreg_loss`.
- `ARPredictor` is an action-conditioned autoregressive Transformer using AdaLN-zero conditioning.
- Effective action dimension for PushT is `frameskip * action_dim = 5 * 2 = 10`.
- `eval.py` uses `stable_worldmodel` CEM/MPC and calls `model.get_cost()`; planning cost is final-step latent MSE to the goal embedding.

### Environment Preparation

Repository path:

```bash
/root/workspace/le-wm
```

Default Python state:

- `python3`: Python 3.11.10
- `python3.10`: available, but `ensurepip` is missing, so `python3.10 -m venv` failed.

Created local environment:

```bash
python3 -m venv --system-site-packages .venv
```

Reason: reuse the existing CUDA PyTorch installation.

Verified package/runtime versions:

- PyTorch: `2.4.1+cu124`
- Torchvision: `0.19.1+cu124`
- CUDA available: `True`
- GPU: NVIDIA L40S, about 46 GB VRAM
- Lightning: `2.6.1`
- `stable-pretraining`: `0.1.6`
- `stable-worldmodel`: `0.0.6`
- Gymnasium: `1.3.0`

Dependency fixes applied:

- Initial `stable-worldmodel[train,env]` install tried to resolve old `gym==0.21` through `stable-baselines3`, which failed on Python 3.11.
- Installed `swig` and built `box2d-py==2.3.5` with `.venv/bin` explicitly on `PATH`.
- Uninstalled `Shimmy` and `mujoco-py` because Gymnasium plugin auto-loading tried to import old `mujoco-py` and required `/root/.mujoco/mujoco210`.
- Uninstalled `stable-baselines3` because it forced an older Gymnasium version; Stage A training/eval for LeWM does not require SB3.
- Upgraded Gymnasium back to `1.3.0`, which is needed by `stable-worldmodel` for `is_space_dtype_shape_equiv`.

Hydra entrypoint smoke checks now work:

```bash
.venv/bin/python train.py --help
MUJOCO_GL=egl .venv/bin/python eval.py --help
```

### Storage and Cache

`stable_worldmodel` uses:

```bash
STABLEWM_HOME
```

Default cache would be:

```bash
/root/.stable_worldmodel
```

But `/root` is on a 20 GB filesystem, which is too small for the PushT dataset. Use:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
```

Filesystem status after dataset preparation:

- `/workspace`: 500 GB total, about 443 GB available after PushT download/decompression.

### Dataset Preparation

Downloaded PushT dataset from Hugging Face:

```bash
hf download quentinll/lewm-pusht pusht_expert_train.h5.zst \
  --repo-type dataset \
  --local-dir /workspace/stable_worldmodel
```

Files:

- `/workspace/stable_worldmodel/pusht_expert_train.h5.zst`
  - compressed size: about 13 GB
  - exact HF metadata size: `13,136,247,974` bytes
- `/workspace/stable_worldmodel/pusht_expert_train.h5`
  - decompressed size: `46,300,921,856` bytes
  - displayed size: about 44 GB

Decompression used Python `zstandard` because no `zstd` CLI was installed.

Raw HDF5 structure:

```text
action      (2336736, 2)          float32
ep_len      (18685,)              int32
ep_offset   (18685,)              int64
episode_idx (2336736,)            int64
pixels      (2336736, 224,224,3)  uint8
proprio     (2336736, 4)          float32
state       (2336736, 7)          float32
step_idx    (2336736,)            int64
```

`stable_worldmodel.data.HDF5Dataset` check with PushT train config:

```python
HDF5Dataset(
    name="pusht_expert_train",
    num_steps=4,
    frameskip=5,
    keys_to_load=["pixels", "action", "proprio", "state"],
    keys_to_cache=["action", "proprio", "state"],
)
```

Dataset loader output:

```text
len: 1981721
columns: ['pixels', 'action', 'proprio', 'state']
action dim: 2
proprio dim: 4
state dim: 7
```

Sample row shapes:

```text
pixels  torch.Size([4, 3, 224, 224])  torch.uint8
action  torch.Size([4, 10])           torch.float32
proprio torch.Size([4, 4])            torch.float32
state   torch.Size([4, 7])            torch.float32
```

The `action` sample shape is `(4, 10)` because PushT has action dimension 2 and `frameskip=5`, so action blocks are flattened to `5 * 2 = 10`.

### Current Stage A Status

Completed:

- Read original LeWM code and configs.
- Built local Python environment.
- Resolved Python 3.11 / Gymnasium / MuJoCo plugin compatibility issues for import and Hydra config parsing.
- Downloaded and decompressed PushT training dataset.
- Verified raw HDF5 shapes.
- Verified `HDF5Dataset` loads PushT with the expected LeWM config.
- Completed short training smoke run after applying a small image transform compatibility fix.

Not yet completed:

- Full original LeWM baseline training.
- Full-budget baseline evaluation with `eval.py`.

### Smoke Run Notes

First smoke attempt:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=8 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-a-smoke \
  output_model_name=lewm_smoke
```

Result: failed during Lightning sanity validation.

Failure:

```text
AttributeError: 'Resize' object has no attribute 'transform'
```

Cause:

- Current `stable-pretraining==0.1.6` has `dt.transforms.Resize` implemented as `class Resize(Transform, v2.Resize)`.
- Its `__call__()` invokes `self.transform(...)`, but the inherited torchvision v2 resize object does not expose that attribute in this environment.

Fix applied in `utils.py`:

- Replaced direct use of `dt.transforms.Resize(...)`.
- Wrapped `torchvision.transforms.v2.Resize(size=img_size)` with `dt.transforms.WrapTorchTransform(...)`.
- Kept the original preprocessing order: `ToImage + Normalize`, then resize.

Second smoke attempt:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=8 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-a-smoke-v2 \
  output_model_name=lewm_smoke
```

Result: success.

Observed smoke metrics:

```text
validate/loss:        0.37510278820991516
validate/pred_loss:   0.06650903820991516
validate/sigreg_loss: 3.4375
fit/loss:             0.4606289267539978
fit/pred_loss:        0.217464879155159
fit/sigreg_loss:      2.703125
```

Model size from trainer summary:

```text
trainable parameters: 18,034,478
```

Smoke artifacts:

```text
/workspace/stable_worldmodel/stage-a-smoke-v2/config.yaml
/workspace/stable_worldmodel/stage-a-smoke-v2/lewm_smoke_epoch_1_object.ckpt
/workspace/stable_worldmodel/stage-a-smoke-v2/lewm_smoke_weights.ckpt
lightning_logs/version_1/checkpoints/epoch=0-step=2.ckpt
lightning_logs/version_1/metrics.csv
```

Artifact sizes:

```text
lewm_smoke_epoch_1_object.ckpt: 72,355,818 bytes
lewm_smoke_weights.ckpt:       216,789,340 bytes
```

### Evaluation Wiring Check

Ran a tiny PushT evaluation using the smoke object checkpoint. This is not a meaningful performance result; it only verifies that `eval.py`, `AutoCostModel`, CEM, `JEPA.get_cost()`, dataset replay, and video/result writing are connected.

Command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
SDL_VIDEODRIVER=dummy MUJOCO_GL=egl .venv/bin/python eval.py \
  --config-name=pusht.yaml \
  policy=stage-a-smoke-v2/lewm_smoke_epoch_1 \
  eval.num_eval=1 \
  eval.goal_offset_steps=5 \
  eval.eval_budget=5 \
  plan_config.horizon=1 \
  plan_config.receding_horizon=1 \
  plan_config.action_block=5 \
  solver.num_samples=2 \
  solver.n_steps=1 \
  solver.topk=1
```

Result:

```text
World swm/PushT-v1 initialized.
2243311 valid starting points found for evaluation.
CEM solve time: 0.2923 seconds
Video saved to /workspace/stable_worldmodel/stage-a-smoke-v2
metrics: {'success_rate': 100.0, 'episode_successes': array([ True]), 'seeds': None}
evaluation_time: 0.9441297054290771 seconds
```

Artifacts:

```text
/workspace/stable_worldmodel/stage-a-smoke-v2/pusht_results.txt
/workspace/stable_worldmodel/stage-a-smoke-v2/rollout_0.mp4
```

Important note: this evaluation used a 2-step smoke-trained model and a tiny CEM budget. The `100.0` success rate is not a baseline score.

### Next Commands

Full baseline command, keeping WandB disabled unless credentials are configured:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py data=pusht \
  wandb.enabled=false \
  subdir=stage-a-pusht-lewm
```

For a shorter first baseline pass, use a reduced epoch budget while keeping batch size and workers close to default:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=5 \
  subdir=stage-a-pusht-lewm-5ep
```

## 2026-05-01 16:45 UTC - Stage B WT-LeWM-Lite smoke

### Public LeWM Weights

Conclusion: original LeWM PushT weights are public.

Hugging Face repos:

- Dataset repo: `quentinll/lewm-pusht`
- Model repo: `quentinll/lewm-pusht`

Model repo files:

```text
config.json  1,313 bytes
weights.pt   72,290,721 bytes
```

Downloaded with:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/hf download quentinll/lewm-pusht weights.pt config.json \
  --repo-type model \
  --local-dir /workspace/stable_worldmodel/hf_pusht
```

Converted to an object checkpoint for `eval.py` / `AutoCostModel`:

```text
/workspace/stable_worldmodel/pusht/lewm_object.ckpt
size: 72,347,232 bytes
```

Conversion result:

```text
missing: []
unexpected: []
```

Direct public-weight inference test:

```text
loaded: JEPA
encode emb: (1, 1, 192)
act_emb: (1, 1, 192)
get_cost output: (1, 2)
cost values: [[2.2487640380859375, 2.2487640380859375]]
```

This confirms the public PushT checkpoint loads and can run `encode()` and `get_cost()` locally.

### WT-LeWM-Lite Implementation

Implemented a minimal WT-LeWM-Lite path while preserving original LeWM.

Changed files:

- `module.py`
  - Added `entity_set_chamfer()`.
  - Added `WorldTokenizerLite`.
  - Added `TokenARPredictor`.
- `jepa.py`
  - Added `WTJEPA`.
  - `WTJEPA.encode()` returns:
    - `emb`: `(B, T, K+1, D)`
    - `global_emb`: `(B, T, D)`
    - `entity_emb`: `(B, T, K, D)`
    - `assignment`: `(B, T, N, K)`
  - `WTJEPA.get_cost()` uses global latent distance plus entity-set Chamfer distance.
- `train.py`
  - Added `wtlejepa_forward()`.
  - Added `wm.type` switch:
    - `lewm`: original JEPA path.
    - `wt_lewm_lite`: world-token path.
  - WT loss:
    - `global_pred_loss`
    - `entity_pred_loss`
    - `sigreg_loss` on all tokens
    - `balance_loss` on tokenizer assignments
- `config/train/wt_lewm_lite.yaml`
  - New training config for Stage B.
  - Default `num_entity_tokens: 6`.

Shape smoke test before training:

```text
emb:        (2, 4, 7, 192)
assignment: (2, 4, 256, 6)
pred:       (2, 3, 7, 192)
global_emb: (2, 4, 192)
entity_emb: (2, 4, 6, 192)
```

Interpretation:

- 7 tokens = 1 global token + 6 entity tokens.
- 256 patch positions = 16 x 16 ViT patch grid for 224 image size and patch size 14.

Static check:

```bash
.venv/bin/python -m py_compile train.py jepa.py module.py utils.py
```

Result: passed.

### WT-LeWM-Lite PushT Smoke Training

Command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_lite data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=4 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-b-wt-lite-smoke \
  output_model_name=wt_lewm_lite_smoke
```

Result: success.

Model summary:

```text
model type: WTJEPA
trainable parameters: 18,941,294
```

Observed smoke metrics:

```text
validate/loss:             71.33587646484375
validate/global_pred_loss: 0.08316927403211594
validate/entity_pred_loss: 69.85426330566406
validate/sigreg_loss:      15.5
validate/balance_loss:     0.0004033709701616317

fit/loss:                  88.62710571289062
fit/global_pred_loss:      0.260967493057251
fit/entity_pred_loss:      87.02238464355469
fit/sigreg_loss:           14.9375
fit/balance_loss:          0.00017301317711826414
```

Important note:

- These are smoke metrics only.
- Entity loss is large because it is currently a raw squared Chamfer distance over untrained tokens.
- This run only verifies that the full Stage B training graph runs, gradients flow, metrics log, and checkpoints save.

Smoke artifacts:

```text
/workspace/stable_worldmodel/stage-b-wt-lite-smoke/config.yaml
/workspace/stable_worldmodel/stage-b-wt-lite-smoke/wt_lewm_lite_smoke_epoch_1_object.ckpt
/workspace/stable_worldmodel/stage-b-wt-lite-smoke/wt_lewm_lite_smoke_weights.ckpt
lightning_logs/version_2/metrics.csv
```

Artifact sizes:

```text
wt_lewm_lite_smoke_epoch_1_object.ckpt: 76,011,210 bytes
wt_lewm_lite_smoke_weights.ckpt:       227,706,457 bytes
```

### WT-LeWM-Lite Inference Check

Loaded the smoke object checkpoint with:

```python
swm.policy.AutoCostModel("stage-b-wt-lite-smoke/wt_lewm_lite_smoke_epoch_1")
```

Direct inference result:

```text
loaded: WTJEPA
emb: (1, 1, 7, 192)
assignment: (1, 1, 256, 6)
get_cost output: (1, 2)
cost values: [[89.15057373046875, 89.15057373046875]]
```

This confirms the WT checkpoint can be loaded as a cost model and can run tokenized `encode()` and `get_cost()`.

### WT-LeWM-Lite Evaluation Wiring Check

Ran a tiny PushT eval using the WT smoke checkpoint. This is not a real performance score.

Command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
SDL_VIDEODRIVER=dummy MUJOCO_GL=egl .venv/bin/python eval.py \
  --config-name=pusht.yaml \
  policy=stage-b-wt-lite-smoke/wt_lewm_lite_smoke_epoch_1 \
  eval.num_eval=1 \
  eval.goal_offset_steps=5 \
  eval.eval_budget=5 \
  plan_config.horizon=1 \
  plan_config.receding_horizon=1 \
  plan_config.action_block=5 \
  solver.num_samples=2 \
  solver.n_steps=1 \
  solver.topk=1
```

Result:

```text
World swm/PushT-v1 initialized.
2243311 valid starting points found for evaluation.
CEM solve time: 0.4200 seconds
Video saved to /workspace/stable_worldmodel/stage-b-wt-lite-smoke
metrics: {'success_rate': 100.0, 'episode_successes': array([ True]), 'seeds': None}
evaluation_time: 1.4221484661102295 seconds
```

Artifacts:

```text
/workspace/stable_worldmodel/stage-b-wt-lite-smoke/pusht_results.txt
/workspace/stable_worldmodel/stage-b-wt-lite-smoke/rollout_0.mp4
```

Important note: the `100.0` success rate is not meaningful because this used a 2-step smoke-trained model and a tiny eval budget.

### Post-Smoke Cleanup Check

Time: 2026-05-01 16:48 UTC

Cleanup:

- Restored the original LeWM `JEPA.get_cost()` method in `jepa.py`.
- Removed the duplicate `WTJEPA.get_cost()` definition so WT-LeWM-Lite uses its own token-aware cost path.
- Added device alignment for `action_candidates` in both LeWM and WT-LeWM-Lite `get_cost()` paths.

Static check:

```bash
.venv/bin/python -m py_compile train.py jepa.py module.py utils.py
```

Result: passed.

Post-cleanup direct inference recheck:

```text
pusht/lewm
  model: JEPA
  cost_shape: (1, 2)
  cost_device: cuda:0
  cost_values: [[11.943588256835938, 11.943588256835938]]

stage-b-wt-lite-smoke/wt_lewm_lite_smoke_epoch_1
  model: WTJEPA
  cost_shape: (1, 2)
  cost_device: cuda:0
  cost_values: [[93.54271697998047, 93.54271697998047]]
```

This confirms both the public baseline checkpoint and the WT smoke checkpoint still load and run `get_cost()` after the cleanup.

### Stage B Current Status

Completed:

- Confirmed public original LeWM PushT weights exist.
- Downloaded public PushT LeWM weights.
- Converted public weights to an object checkpoint.
- Tested public checkpoint load and direct inference.
- Implemented WT-LeWM-Lite.
- Added WT-LeWM-Lite training config.
- Ran WT shape smoke test.
- Ran WT PushT smoke training.
- Tested WT checkpoint load and direct inference.
- Ran WT tiny eval wiring check.

Not yet completed:

- Full WT-LeWM-Lite training.
- Meaningful WT vs LeWM prediction comparison.
- Meaningful WT vs LeWM planning comparison.
- Token assignment visualization.
- Token usage diagnostics beyond balance loss.

### Next Commands

Shorter non-smoke Stage B run:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_lite data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=5 \
  subdir=stage-b-wt-lite-pusht-5ep
```

Full Stage B run:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_lite data=pusht \
  wandb.enabled=false \
  subdir=stage-b-wt-lite-pusht
```

## 2026-05-01 16:57 UTC - LeWM baseline dataset-training clarification

Question: does `docs/LeWorldModel.pdf` say the original LeWM baseline was trained jointly on multiple datasets?

Conclusion: no. The PDF describes evaluation across multiple environments, but the training description indicates separate per-environment/per-dataset world-model training rather than one model trained on a combined dataset mixture.

Evidence from the PDF:

- Section 4.1 says the paper evaluates LeWM across multiple environments and keeps hyperparameters fixed across environments. This is about evaluation and hyperparameter reuse, not joint multi-dataset training.
- Appendix E lists each environment and dataset separately.
- Appendix E says TwoRoom world models are trained on that dataset for 10 epochs.
- Appendix E says PushT uses the Zhou et al. dataset and trains each world model for 10 epochs.
- Appendix E says OGBench-Cube world models are trained on that dataset for 10 epochs.
- Appendix E says Reacher world models are trained for 10 epochs on its own 10,000-episode dataset.

Implication for our reproduction:

- Stage A/Stage B PushT reproduction should train/evaluate on the PushT dataset only.
- We should not concatenate PushT, TwoRoom, OGBench-Cube, and Reacher unless we intentionally design a new multi-dataset experiment.

## 2026-05-01 16:58 UTC - Baseline config files in current codebase

Question: can the corresponding original LeWM baseline config files be found in the current codebase?

Conclusion: yes, partially. The current repo has one generic LeWM training config plus per-environment dataset fragments, rather than separate full training YAML files for every environment.

Training configs:

- Main baseline training config: `config/train/lewm.yaml`
- PushT dataset fragment: `config/train/data/pusht.yaml`
- TwoRoom dataset fragment: `config/train/data/tworoom.yaml`
- OGBench-Cube dataset fragment: `config/train/data/ogb.yaml`
- Reacher/DMC dataset fragment: `config/train/data/dmc.yaml`

Usage examples:

```bash
# PushT baseline, default
.venv/bin/python train.py data=pusht

# TwoRoom baseline
.venv/bin/python train.py data=tworoom

# OGBench-Cube baseline
.venv/bin/python train.py data=ogb

# Reacher baseline
.venv/bin/python train.py data=dmc
```

Evaluation configs:

- `config/eval/pusht.yaml`
- `config/eval/tworoom.yaml`
- `config/eval/cube.yaml`
- `config/eval/reacher.yaml`

The public PushT model repo also provides `/workspace/stable_worldmodel/hf_pusht/config.json`. It matches the important PushT architecture settings used locally: ViT tiny, patch size 14, image size 224, predictor depth 6, 16 heads, embedding dimension 192, dropout 0.1, action encoder input dimension 10.

Important reproduction note:

- `config/train/lewm.yaml` currently defaults to `trainer.max_epochs: 100`.
- `docs/LeWorldModel.pdf` Appendix E says each world model is trained for 10 epochs on the corresponding dataset.
- For a paper-style PushT reproduction, use `trainer.max_epochs=10` explicitly.

## 2026-05-01 17:01 UTC - Dataset readiness and WT-LeWM-Lite smoke confirmation

Question: are datasets downloaded, and can WT-LeWM-Lite training start?

Conclusion:

- PushT data needed for current Stage B is downloaded, decompressed, and loadable.
- The full multi-environment set is not downloaded in this workspace; only PushT is present among the train-config datasets.
- WT-LeWM-Lite can start training on PushT now.

Files currently present:

```text
/workspace/stable_worldmodel/pusht_expert_train.h5       46,300,921,856 bytes
/workspace/stable_worldmodel/pusht_expert_train.h5.zst   13,136,247,974 bytes
/workspace/stable_worldmodel/hf_pusht/config.json        1,313 bytes
/workspace/stable_worldmodel/pusht/lewm_object.ckpt      72,347,232 bytes
```

Not observed in `/workspace/stable_worldmodel` during this check:

- TwoRoom dataset (`tworoom`)
- OGBench-Cube dataset (`ogbench/cube_single_expert`)
- Reacher dataset (`reacher` / `dmc/reacher_random`)

PushT dataset load check:

```text
dataset_len: 1,981,721
column_names: ['pixels', 'action', 'proprio', 'state']
pixels:  (4, 3, 224, 224), torch.uint8
action:  (4, 10), torch.float32
proprio: (4, 4), torch.float32
state:   (4, 7), torch.float32
```

Static code check:

```bash
.venv/bin/python -m py_compile train.py jepa.py module.py utils.py
```

Result: passed.

WT-LeWM-Lite smoke command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_lite data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=4 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-b-wt-lite-smoke-confirm \
  output_model_name=wt_lewm_lite_smoke_confirm
```

Result: success. Training stopped normally at `max_steps=2`.

Smoke metrics:

```text
validate/loss:             62.053504943847656
validate/global_pred_loss: 0.07729346305131912
validate/entity_pred_loss: 60.6324577331543
validate/sigreg_loss:      14.9375
validate/balance_loss:     0.00038807158125564456

fit/loss:                  86.6034164428711
fit/global_pred_loss:      0.2417299747467041
fit/entity_pred_loss:      85.03356170654297
fit/sigreg_loss:           14.75
fit/balance_loss:          0.0003391187055967748
```

Smoke artifacts:

```text
/workspace/stable_worldmodel/stage-b-wt-lite-smoke-confirm/config.yaml
/workspace/stable_worldmodel/stage-b-wt-lite-smoke-confirm/wt_lewm_lite_smoke_confirm_epoch_1_object.ckpt
/workspace/stable_worldmodel/stage-b-wt-lite-smoke-confirm/wt_lewm_lite_smoke_confirm_weights.ckpt
```

Artifact sizes:

```text
wt_lewm_lite_smoke_confirm_epoch_1_object.ckpt: 76,013,818 bytes
wt_lewm_lite_smoke_confirm_weights.ckpt:       227,706,521 bytes
```

Post-smoke checkpoint load/inference check:

```text
loaded: WTJEPA
cost_shape: (1, 2)
cost_device: cuda:0
cost_values: [[74.3612060546875, 74.3612060546875]]
```

Decision:

- Proceed with PushT WT-LeWM-Lite training.
- Do not start multi-environment experiments until TwoRoom, OGBench-Cube, and Reacher datasets are downloaded and separately verified.

## 2026-05-01 17:10 UTC - Started WT-LeWM-Lite PushT training with W&B

Started formal WT-LeWM-Lite training on PushT in a detached `tmux` session so the run can continue if the chat/window disconnects.

W&B:

- Status: enabled and syncing.
- Entity: `edward20121127`
- Project: `lewm`
- Run name: `wt_lewm_lite_pusht_10ep_wandb`
- Run id: `stage-b-wt-lite-pusht-10ep-wandb`
- Run URL: `https://wandb.ai/edward20121127/lewm/runs/stage-b-wt-lite-pusht-10ep-wandb`
- Note: the W&B API key is intentionally not recorded in this log.

Local run:

```text
tmux session: wt_lewm_lite_pusht_10ep
run dir:      /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb
train log:    /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/train.log
```

Command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_lite data=pusht \
  wandb.enabled=true \
  wandb.config.entity=edward20121127 \
  wandb.config.project=lewm \
  wandb.config.name=wt_lewm_lite_pusht_10ep_wandb \
  wandb.config.id=stage-b-wt-lite-pusht-10ep-wandb \
  trainer.max_epochs=10 \
  subdir=stage-b-wt-lite-pusht-10ep-wandb \
  output_model_name=wt_lewm_lite_pusht_10ep
```

Initial status check:

```text
tmux session is alive.
GPU: NVIDIA L40S, 17,845 MiB used, 100% utilization.
First validation metrics observed:
  validate/loss:             131.61602783203125
  validate/global_pred_loss: 0.08526850491762161
  validate/entity_pred_loss: 84.28076934814453
  validate/sigreg_loss:      524.0
  validate/balance_loss:     0.0004067940462846309
```

Useful monitoring commands:

```bash
tmux attach -t wt_lewm_lite_pusht_10ep
tail -f /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/train.log
nvidia-smi
```

## 2026-05-02 06:55 UTC - WT-LeWM-Lite 10-epoch run completed and initial eval

Training completed normally:

```text
Trainer.fit stopped: max_epochs=10 reached.
final global_step: 139330
```

Final artifacts:

```text
/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_epoch_10_object.ckpt
/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_weights.ckpt
/root/workspace/le-wm/lewm/stage-b-wt-lite-pusht-10ep-wandb/checkpoints/epoch=9-step=139330.ckpt
```

Final epoch metrics:

```text
fit/loss:                   1.4246423244476318
fit/entity_pred_loss:       0.15700377523899078
fit/global_pred_loss:       0.017533648759126663
fit/sigreg_loss:            13.875
fit/balance_loss:           0.010485946200788021

validate/loss:              1.3981984853744507
validate/entity_pred_loss:  0.08564411848783493
validate/global_pred_loss:  0.009473666548728943
validate/sigreg_loss:       14.477108001708984
validate/balance_loss:      0.010449272580444813
```

Checkpoint sanity check:

```text
loaded: WTJEPA
device: cuda:0
get_cost output shape: (1, 2)
```

Tiny final-check eval:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
SDL_VIDEODRIVER=dummy MUJOCO_GL=egl .venv/bin/python eval.py \
  --config-name=pusht.yaml \
  policy=stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_epoch_10 \
  eval.num_eval=1 \
  eval.goal_offset_steps=5 \
  eval.eval_budget=5 \
  plan_config.horizon=1 \
  plan_config.receding_horizon=1 \
  plan_config.action_block=5 \
  solver.num_samples=2 \
  solver.n_steps=1 \
  solver.topk=1
```

Result:

```text
success_rate: 100.0
episode_successes: [True]
```

Small same-seed WT vs public LeWM comparison. This is a quick diagnostic, not a publishable result.

Shared settings:

```text
seed: 123
eval.num_eval: 5
eval.goal_offset_steps: 25
eval.eval_budget: 25
plan_config.horizon: 5
plan_config.receding_horizon: 5
plan_config.action_block: 5
solver.num_samples: 64
solver.n_steps: 5
solver.topk: 8
sampled dataset rows: [37292, 125949, 1388279, 1593204, 2122162]
```

WT-LeWM-Lite result:

```text
policy: stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_epoch_10
success_rate: 60.0
episode_successes: [True, False, False, True, True]
CEM solve time: 2.2014 seconds
video dir: /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb
```

Public LeWM baseline result:

```text
policy: pusht/lewm
success_rate: 20.0
episode_successes: [False, False, False, True, False]
CEM solve time: 2.0336 seconds
video dir: /workspace/stable_worldmodel/pusht
```

Interpretation:

- The sample is too small for a conclusion.
- It is enough to justify running a larger fixed-seed comparison.
- WT's planning interface, object checkpoint loading, and video writing all work on the final checkpoint.

Added token visualization helper:

```text
scripts/visualize_wt_tokens.py
```

Generated token overlay videos:

```text
/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/token_viz/wt_lewm_lite_pusht_10ep_epoch_10_idx37292_n32_tokens.mp4
/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/token_viz/wt_lewm_lite_pusht_10ep_epoch_10_idx125949_n32_tokens.mp4
/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/token_viz/wt_lewm_lite_pusht_10ep_epoch_10_idx1593204_n16_tokens.mp4
```

Observed token usage stats from the three sampled clips:

```text
idx37292:
  occupancy: [0.2044, 0.0982, 0.1518, 0.2020, 0.1471, 0.1974]
  effective_tokens: 5.8357 / 6
  empty_rate_occupancy_lt_0.01: 0.0
  assignment_entropy_mean: 1.6302

idx125949:
  occupancy: [0.2111, 0.1027, 0.1378, 0.2092, 0.1340, 0.2051]
  effective_tokens: 5.7934 / 6
  empty_rate_occupancy_lt_0.01: 0.0
  assignment_entropy_mean: 1.6155

idx1593204:
  occupancy: [0.2089, 0.0986, 0.1416, 0.2075, 0.1387, 0.2046]
  effective_tokens: 5.7959 / 6
  empty_rate_occupancy_lt_0.01: 0.0
  assignment_entropy_mean: 1.6178
```

Initial token-diagnostic conclusion:

- No obvious token collapse in these clips.
- All six entity tokens are used.
- Occupancy is somewhat uneven but healthy for this first WT-LeWM-Lite run.
- Need human inspection of overlay videos to judge whether tokens track useful scene factors or mostly partition background/appearance.

## 2026-05-02 07:10 UTC - Expanded 50-episode light-budget planning comparison

Expanded the same-seed planning comparison from 5 episodes to 50 episodes.

Shared settings:

```text
seed: 123
eval.num_eval: 50
eval.goal_offset_steps: 25
eval.eval_budget: 25
plan_config.horizon: 5
plan_config.receding_horizon: 5
plan_config.action_block: 5
solver.num_samples: 64
solver.n_steps: 5
solver.topk: 8
```

Sampled dataset rows:

```text
[18057, 37292, 38924, 61048, 125946, 351226, 390049, 413368, 433490,
 433545, 498328, 499973, 514877, 543366, 544249, 566037, 574685, 575056,
 597656, 626886, 645101, 778868, 813316, 959137, 975595, 1027771, 1052060,
 1056635, 1169369, 1205515, 1217461, 1365066, 1388253, 1471281, 1593149,
 1723296, 1728689, 1838825, 1846639, 1851345, 1862417, 1895944, 1913145,
 1923865, 1952431, 2012880, 2074950, 2122121, 2156261, 2165700]
```

WT-LeWM-Lite:

```text
policy: stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_epoch_10
success_rate: 48.0
successes: 24 / 50
CEM solve time: 19.4107 seconds
video dir: /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb
```

Public LeWM baseline:

```text
policy: pusht/lewm
success_rate: 44.0
successes: 22 / 50
CEM solve time: 19.4066 seconds
video dir: /workspace/stable_worldmodel/pusht
```

Paired comparison:

```text
both succeeded: 19
both failed:    23
WT only:        5 rows  [37292, 566037, 813316, 1388253, 2165700]
LeWM only:      3 rows  [544249, 1205515, 1723296]
net WT gain:    +2 / 50 episodes
```

Interpretation:

- WT-LeWM-Lite is slightly above the public LeWM baseline under this light-budget setting.
- The margin is small and should not be treated as a strong result.
- Since both models use the same sampled episodes and similar CEM solve time, the comparison is a useful diagnostic.
- Next stronger evaluation should use either the default CEM budget or multiple seeds with the same light budget.

## 2026-05-02 07:31 UTC - Default PushT eval comparison

Ran the codebase default PushT evaluation configuration, only overriding the policy name.

Default eval settings:

```text
seed: 42
eval.num_eval: 50
eval.goal_offset_steps: 25
eval.eval_budget: 50
plan_config.horizon: 5
plan_config.receding_horizon: 5
plan_config.action_block: 5
solver.num_samples: 300
solver.n_steps: 30
solver.topk: 30
```

Sampled dataset rows:

```text
[150187, 159883, 201656, 209210, 216281, 221571, 305393, 388512, 429216,
 472611, 532318, 645504, 829098, 867812, 941648, 1015425, 1028336, 1038327,
 1043460, 1054182, 1054375, 1175223, 1206116, 1237214, 1279178, 1299073,
 1475334, 1504936, 1529287, 1582218, 1627801, 1635424, 1673952, 1715192,
 1768147, 1775706, 1805133, 1816073, 1823056, 1832756, 1920150, 1933212,
 1962500, 2005033, 2005680, 2069969, 2083086, 2164264, 2263297, 2275346]
```

WT-LeWM-Lite:

```text
policy: stage-b-wt-lite-pusht-10ep-wandb/wt_lewm_lite_pusht_10ep_epoch_10
success_rate: 62.0
successes: 31 / 50
CEM solve time: 231.6564 / 231.6683 seconds
video dir: /workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb
```

Public LeWM baseline:

```text
policy: pusht/lewm
success_rate: 98.0
successes: 49 / 50
CEM solve time: 217.0253 / 217.2337 seconds
video dir: /workspace/stable_worldmodel/pusht
```

Paired comparison:

```text
both succeeded: 30
both failed:    0
WT only:        1 row   [1054182]
LeWM only:      19 rows [159883, 429216, 867812, 941648, 1015425, 1028336, 1038327,
                         1054375, 1175223, 1475334, 1627801, 1635424, 1775706,
                         1805133, 1816073, 1832756, 1962500, 2263297, 2275346]
net WT delta:   -18 / 50 episodes
```

Interpretation:

- Under the codebase default eval, current WT-LeWM-Lite is clearly behind the public LeWM baseline.
- The earlier light-budget result was only a diagnostic and should not be used as evidence of improvement.
- The default-budget result suggests the tokenized planning cost or token dynamics is not yet competitive with the public CLS-only LeWM checkpoint.
- The next useful analysis is not another training run immediately, but inspecting default-eval failure videos and token overlays for the 19 LeWM-only rows.

## 2026-05-02 08:45 UTC - WT planning cost ablation

Motivation:

- Default WT-LeWM-Lite planning uses `global_cost + 1.0 * entity_chamfer`.
- The default eval result was much worse than public LeWM.
- Hypothesis: entity-set Chamfer is useful for training prediction but too noisy or miscalibrated as a direct MPC goal cost.

Implemented eval-time WT planning cost overrides:

```text
jepa.py:
  WTJEPA.criterion() now supports:
    mode=global_only
    mode=entity_only
    mode=global_entity with configurable entity_weight

eval.py:
  optional Hydra override:
    +wt_planning_cost.mode=...
    +wt_planning_cost.entity_weight=...
    +wt_planning_cost.global_weight=...
```

All runs below use the codebase default PushT eval settings:

```text
seed: 42
eval.num_eval: 50
eval.goal_offset_steps: 25
eval.eval_budget: 50
plan_config.horizon: 5
plan_config.receding_horizon: 5
plan_config.action_block: 5
solver.num_samples: 300
solver.n_steps: 30
solver.topk: 30
```

Same sampled rows as the default eval comparison:

```text
[150187, 159883, 201656, 209210, 216281, 221571, 305393, 388512, 429216,
 472611, 532318, 645504, 829098, 867812, 941648, 1015425, 1028336, 1038327,
 1043460, 1054182, 1054375, 1175223, 1206116, 1237214, 1279178, 1299073,
 1475334, 1504936, 1529287, 1582218, 1627801, 1635424, 1673952, 1715192,
 1768147, 1775706, 1805133, 1816073, 1823056, 1832756, 1920150, 1933212,
 1962500, 2005033, 2005680, 2069969, 2083086, 2164264, 2263297, 2275346]
```

Results:

```text
Public LeWM baseline:
  success_rate: 98.0  (49 / 50)

WT default, global + 1.0 entity:
  success_rate: 62.0  (31 / 50)

WT global_only:
  success_rate: 74.0  (37 / 50)

WT entity_only:
  success_rate: 14.0  (7 / 50)

WT global + 0.01 entity:
  success_rate: 76.0  (38 / 50)

WT global + 0.03 entity:
  success_rate: 82.0  (41 / 50)

WT global + 0.1 entity:
  success_rate: 76.0  (38 / 50)

WT global + 0.3 entity:
  success_rate: 70.0  (35 / 50)
```

Interpretation:

- The user's suspicion was correct: planning cost composition matters a lot.
- `entity_only` is very poor, so entity Chamfer by itself is not a good PushT goal cost.
- `global_only` improves WT from `62%` to `74%`, so the default entity weight was hurting CEM.
- A small entity contribution helps: `global + 0.03 * entity` reached `82%`, the best WT result so far.
- Larger entity weights degrade performance again.
- Even the best WT cost ablation is still clearly below the public LeWM baseline's `98%`.

Best ablation details for `global + 0.03 entity`:

```text
failed rows:
  [216281, 941648, 1015425, 1028336, 1475334, 1627801, 1635424, 1832756, 2263297]

WT-only vs public LeWM:
  [1054182]

public-LeWM-only vs WT:
  [216281, 941648, 1015425, 1028336, 1475334, 1627801, 1635424, 1832756, 2263297]

gains vs original WT cost:
  [159883, 429216, 867812, 1038327, 1054375, 1175223, 1775706, 1805133,
   1816073, 1920150, 1962500, 2164264, 2275346]

losses vs original WT cost:
  []

gains vs global_only:
  [867812, 1823056, 1920150, 2164264]

losses vs global_only:
  []
```

Current working conclusion:

- WT-LeWM-Lite learned a usable global token.
- Entity tokens are not ready to dominate planning cost.
- Entity cost may contain weak useful signal, but it needs calibration, object-specific selection, or a different matching/cost formulation.
- Next analysis should inspect the 9 remaining failures under `rho=0.03`, plus compare their token overlays against public LeWM successes.

## 2026-05-02 10:40 UTC - Single entity-token planning ablation

Question:

- Which individual WT entity token is most useful as a planning cost?
- Which individual entity token is most useful when added to the global token?

Implemented eval-time WT planning cost overrides:

```text
jepa.py:
  WTJEPA.criterion() now supports:
    mode=entity_token_only
    mode=global_entity_token
    planning_entity_token_idx = 0..5

eval.py:
  optional Hydra override:
    +wt_planning_cost.entity_token_idx=...
```

Definition:

- `entity_token_only` uses same-slot MSE between predicted entity token `i` and goal entity token `i`.
- `global_entity_token` uses `global_cost + 0.03 * entity_token_i_cost`.
- This is not Chamfer matching; it tests fixed learned slots directly.

All runs use the same default PushT eval settings and the same sampled 50 rows as above:

```text
seed: 42
eval.num_eval: 50
eval.goal_offset_steps: 25
eval.eval_budget: 50
solver.num_samples: 300
solver.n_steps: 30
solver.topk: 30
```

Results:

```text
Entity token only:
  token0: 20.0  (10 / 50)
  token1:  2.0  ( 1 / 50)
  token2: 12.0  ( 6 / 50)
  token3: 12.0  ( 6 / 50)
  token4:  6.0  ( 3 / 50)
  token5: 14.0  ( 7 / 50)

Global + 0.03 * single entity token:
  token0: 80.0  (40 / 50)
  token1: 78.0  (39 / 50)
  token2: 74.0  (37 / 50)
  token3: 82.0  (41 / 50)
  token4: 78.0  (39 / 50)
  token5: 82.0  (41 / 50)
```

Reference points from the previous ablation:

```text
WT global_only:                  74.0  (37 / 50)
WT global + 0.03 all-entity set: 82.0  (41 / 50)
Public LeWM baseline:            98.0  (49 / 50)
```

Best rows and paired deltas:

```text
Best entity-token-only:
  token0, 20.0

Best global + single token:
  token3, 82.0
  token5, 82.0

token3 vs global_only:
  gains:  [216281, 867812, 1028336, 1920150, 2164264]
  losses: [2275346]

token5 vs global_only:
  gains:  [216281, 867812, 1028336, 1475334, 1920150]
  losses: [2275346]

token3 vs global + 0.03 all-entity set:
  gains:  [216281, 1028336]
  losses: [1823056, 2275346]

token5 vs global + 0.03 all-entity set:
  gains:  [216281, 1028336, 1475334]
  losses: [1823056, 2164264, 2275346]
```

Interpretation:

- Token0 is the best standalone entity cost, but standalone entity-token planning is still weak.
- Token3 and token5 are the best auxiliary tokens when added to global cost; both tie the all-entity-set result at `82%`.
- No single entity token beats the best all-entity-set cost under this seed and budget.
- The ranking changes between `entity_token_only` and `global_entity_token`, so standalone planning quality is not the same as auxiliary value.
- The entity tokens appear more useful as small correction terms to global planning than as independent goal states.

## 2026-05-02 11:25 UTC - WT-LeWM v2 MVP implementation and Stage 1 start

Implemented the first WT-LeWM v2 MVP from `docs/wt_lewm_v2_detailed_plan.md`.

Scope:

- Added `ProtectedWTJEPA`.
- The global path loads public `pusht/lewm` and is frozen.
- The slot branch is trainable and separate from the global path.
- Planning defaults to global-only, so v2 should preserve public LeWM behavior before slot-cost sweeps.
- Added temporal object/register slots:
  - `num_object_slots=3`
  - `num_register_slots=1`
- Replaced v1 per-frame soft pooling with `TemporalSlotTokenizer`.
- Added previous-slot temporal initialization through recurrent slot carry.
- Added learnable Slot Attention logit scale.
- Added `SlotFeatureDecoder` to reconstruct frozen LeWM teacher patch features.
- Added `FactorizedSlotPredictor` for later slot dynamics without same-frame causal token order bias.
- Added Stage 1 training forward:
  - `slot_feat_loss`
  - `alive_loss`
  - assignment entropy metric
  - assignment pmax metric
  - dead-slot metric

Files changed for v2:

```text
jepa.py
module.py
train.py
config/train/wt_lewm_v2.yaml
```

Stage 1 loss:

```text
loss = 1.0 * slot_feat_loss + 0.05 * alive_loss
slot_dyn.weight = 0.0
```

This intentionally matches the v2 plan's first stage: feature reconstruction and alive regularization first, before adding temporal contrast or slot dynamics.

Smoke checks:

```text
.venv/bin/python -m py_compile module.py jepa.py train.py eval.py scripts/visualize_wt_tokens.py
```

Result: passed.

Tiny train smoke:

```text
STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=4 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-c-wt-v2-smoke \
  output_model_name=wt_lewm_v2_smoke
```

Smoke result:

```text
fit/loss:                         1.000806
fit/slot_feat_loss:               1.000806
fit/alive_loss:                   0.0
fit/assignment_entropy_metric:    1.339977
fit/assignment_pmax_metric:       0.345496
fit/dead_slot_metric:             0.0
validate/loss_epoch:              0.936201
validate/slot_feat_loss_epoch:    0.936201
validate/assignment_entropy_epoch 1.386199
validate/assignment_pmax_epoch:   0.254350
```

Smoke checkpoint:

```text
/workspace/stable_worldmodel/stage-c-wt-v2-smoke/wt_lewm_v2_smoke_epoch_1_object.ckpt
/workspace/stable_worldmodel/stage-c-wt-v2-smoke/wt_lewm_v2_smoke_weights.ckpt
```

Checkpoint load / cost smoke:

```text
swm.policy.AutoCostModel("stage-c-wt-v2-smoke/wt_lewm_v2_smoke_epoch_1")
planning_cost_mode = global_only
get_cost dummy output shape: (1, 2)
finite: True
```

Tiny eval smoke:

```text
MUJOCO_GL=egl .venv/bin/python eval.py \
  policy=stage-c-wt-v2-smoke/wt_lewm_v2_smoke_epoch_1 \
  eval.num_eval=1 eval.eval_budget=5 eval.goal_offset_steps=5 \
  plan_config.horizon=1 plan_config.receding_horizon=1 plan_config.action_block=5 \
  solver.num_samples=2 solver.n_steps=1 solver.topk=1 \
  +wt_planning_cost.mode=global_only \
  output.filename=pusht_v2_smoke_eval.txt
```

Result:

```text
success_rate: 100.0
CEM solve time: 0.2610 seconds
```

Started Stage 1 training in tmux:

```text
tmux session:
  wt_lewm_v2_stage1_pusht_10ep

command:
  cd /root/workspace/le-wm
  export STABLEWM_HOME=/workspace/stable_worldmodel
  export MUJOCO_GL=egl
  .venv/bin/python train.py --config-name=wt_lewm_v2 \
    wandb.enabled=false \
    subdir=stage-c-wt-v2-stage1-pusht-10ep \
    output_model_name=wt_lewm_v2_stage1_pusht_10ep

log:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep.log

run dir:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep
```

Notes:

- First W&B attempt failed with `wandb.errors.errors.CommError: permission denied`; the run was restarted with `wandb.enabled=false`.
- `slot_predictor` is intentionally unused in Stage 1 because `slot_dyn.weight=0.0`; it is implemented for Stage 2.
- Global public LeWM params are frozen; smoke load confirmed `global_frozen=True`.

## 2026-05-02 12:59 UTC - WT-LeWM v2 MVP hardening and corrected Stage 1 start

User review conclusion:

- The v2 skeleton is directionally correct, but the previous implementation was still an MVP.
- Before treating Stage 1 as an interpretable experiment, fix hidden-dim coupling, slot-dim assumptions, slot init mismatch, feature-reconstruction shortcut diagnostics, and decoder-mask visualization.

Stopped earlier experimental sessions:

```text
wt_lewm_v2_stage1_pusht_10ep
wt_lewm_v2_stage1_pusht_10ep_v2fix
```

Reason:

- They were started before the anti-shortcut diagnostics and Stage-1 freezing cleanup were in place.
- Their partial outputs should be treated as discarded setup runs.

Implemented hardening:

```text
module.py:
  TemporalSlotTokenizer now supports slot_sample_init.
  Default slot init is deterministic.
  slots_logsigma initializes to log(slot_init_scale), not 0.
  slots_logsigma requires grad only when slot_sample_init=true.

train.py:
  v2 teacher patch hidden dim now comes from global_model.encoder.config.hidden_size.
  slot_dim is enforced to match frozen global embedding dim.
  Stage 1 freezes slot_predictor when slot_dyn.weight <= 0.
  Added diagnostics:
    normal_recon_mse_metric
    pos_only_recon_mse_metric
    pos_only_recon_delta_metric
    slot_shuffle_recon_mse_metric
    slot_shuffle_recon_delta_metric
    decoder_mask_entropy_metric
    decoder_mask_pmax_metric
    object_slot_mass_metric
    register_slot_mass_metric

config/train/wt_lewm_v2.yaml:
  Added slot_init_scale=0.02
  Added slot_sample_init=false

scripts/visualize_wt_tokens.py:
  Now renders both tokenizer assignment and decoder slot_recon_masks.
  Stats JSON now has separate assignment and decoder_masks sections.
```

Verification:

```text
.venv/bin/python -m py_compile module.py jepa.py train.py eval.py scripts/visualize_wt_tokens.py
```

Result: passed.

Tiny train smoke:

```text
STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=4 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-c-wt-v2-smoke-v2fix2b \
  output_model_name=wt_lewm_v2_smoke_v2fix2b
```

Smoke result:

```text
trainable params:                    977,858
non-trainable params:             22,672,558
unused parameter check:               passed

fit/loss:                             1.070805
fit/slot_feat_loss:                   1.070805
fit/assignment_entropy_metric:        1.386078
fit/assignment_pmax_metric:           0.255327
fit/decoder_mask_entropy_metric:      1.386279
fit/decoder_mask_pmax_metric:         0.251851
fit/pos_only_recon_delta_metric:     -0.032354
fit/slot_shuffle_recon_delta_metric:  0.000082

validate/loss_epoch:                  0.977692
validate/assignment_pmax_metric:      0.254266
validate/decoder_mask_pmax_metric:    0.251167
validate/pos_only_recon_delta_metric: 0.059219
validate/slot_shuffle_recon_delta:    0.000389
```

Interpretation of smoke diagnostics:

- Early assignment and decoder masks are still near-uniform, as expected before meaningful Stage-1 training.
- The new diagnostics expose whether reconstruction is relying on slots:
  - pos-only delta should become clearly positive if slots matter beyond position templates.
  - shuffle delta should become clearly positive if batch-specific slot content matters.
- Stage-1 now trains only the slot tokenizer/projector/decoder path; slot dynamics remain frozen until Stage 2.

Shape / gradient check:

```text
global_emb:        (2, 4, 192)
slot_emb:          (2, 4, 4, 192)
assignment:        (2, 4, 256, 4)
slot_recon:        (2, 4, 256, 192)
slot_recon_masks:  (2, 4, 256, 4)
teacher_patches:   (2, 4, 256, 192)
act_emb:           (2, 4, 192)

global trainable params:                0
global params with grad:                0
slot predictor trainable params:        0
slots_logsigma requires_grad:       False
```

Checkpoint load / cost smoke:

```text
policy: stage-c-wt-v2-smoke-v2fix2b/wt_lewm_v2_smoke_v2fix2b_epoch_1
planning_cost_mode: global_only
cost_shape: (1, 2)
finite: True
```

Tiny eval smoke:

```text
MUJOCO_GL=egl .venv/bin/python eval.py \
  policy=stage-c-wt-v2-smoke-v2fix2b/wt_lewm_v2_smoke_v2fix2b_epoch_1 \
  eval.num_eval=1 eval.eval_budget=5 eval.goal_offset_steps=5 \
  plan_config.horizon=1 plan_config.receding_horizon=1 plan_config.action_block=5 \
  solver.num_samples=2 solver.n_steps=1 solver.topk=1 \
  +wt_planning_cost.mode=global_only \
  output.filename=pusht_v2fix2b_smoke_eval.txt
```

Result:

```text
success_rate: 100.0
CEM solve time: 0.2352 seconds
```

Token visualization smoke:

```text
video:
  /workspace/stable_worldmodel/stage-c-wt-v2-smoke-v2fix2b/token_viz/wt_lewm_v2_smoke_v2fix2b_epoch_1_idx208667_n2_tokens.mp4

stats:
  /workspace/stable_worldmodel/stage-c-wt-v2-smoke-v2fix2b/token_viz/wt_lewm_v2_smoke_v2fix2b_epoch_1_idx208667_n2_stats.json
```

Started corrected Stage 1 training in tmux:

```text
tmux session:
  wt_lewm_v2_stage1_pusht_10ep_v2fix2

command:
  cd /root/workspace/le-wm
  export STABLEWM_HOME=/workspace/stable_worldmodel
  export MUJOCO_GL=egl
  .venv/bin/python train.py --config-name=wt_lewm_v2 \
    wandb.enabled=false \
    subdir=stage-c-wt-v2-stage1-pusht-10ep-v2fix2 \
    output_model_name=wt_lewm_v2_stage1_pusht_10ep_v2fix2

log:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep-v2fix2.log

run dir:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep-v2fix2
```

Early tmux sanity:

```text
trainable params:        977 K
non-trainable params:   22.7 M
optimizer grad tensors: 32
unused parameter check: all tracked parameters received gradients on first backward pass

initial validate/loss_epoch:                  1.011220
initial validate/assignment_pmax_metric:      0.258485
initial validate/decoder_mask_pmax_metric:    0.253093
initial validate/pos_only_recon_delta_metric: 0.012875
initial validate/slot_shuffle_recon_delta:   -0.000152
```

Current status:

- Corrected Stage 1 is running.
- This run is suitable for Stage-1 diagnostics, not for final PushT success-rate claims yet.
- Next checkpoint review should inspect loss curves plus assignment/decoder-mask videos before enabling slot dynamics or slot costs.

## 2026-05-02 13:22 UTC - Restarted v2 Stage 1 with W&B and profiled memory

Issue:

- The corrected v2 Stage-1 run was initially launched with `wandb.enabled=false`.
- Reason: the earlier default W&B attempt used `entity=lewm` and failed with `wandb.errors.errors.CommError: permission denied`.

W&B permission test:

```text
entity:  edward20121127
project: lewm
result:  success

test run:
  https://wandb.ai/edward20121127/lewm/runs/wt-lewm-v2-wandb-permission-test
```

Stopped the no-W&B corrected run:

```text
tmux session:
  wt_lewm_v2_stage1_pusht_10ep_v2fix2

observed nvidia-smi memory before stopping:
  6868 MiB
```

Started W&B corrected Stage 1:

```text
tmux session:
  wt_lewm_v2_stage1_pusht_10ep_v2fix2_wandb

command:
  cd /root/workspace/le-wm
  export STABLEWM_HOME=/workspace/stable_worldmodel
  export MUJOCO_GL=egl
  .venv/bin/python train.py --config-name=wt_lewm_v2 \
    wandb.enabled=true \
    wandb.config.entity=edward20121127 \
    wandb.config.project=lewm \
    wandb.config.name=wt_lewm_v2_stage1_pusht_10ep_v2fix2_wandb \
    wandb.config.id=stage-c-wt-v2-stage1-pusht-10ep-v2fix2-wandb \
    subdir=stage-c-wt-v2-stage1-pusht-10ep-v2fix2-wandb \
    output_model_name=wt_lewm_v2_stage1_pusht_10ep_v2fix2_wandb

W&B:
  https://wandb.ai/edward20121127/lewm/runs/stage-c-wt-v2-stage1-pusht-10ep-v2fix2-wandb

log:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep-v2fix2-wandb.log

run dir:
  /workspace/stable_worldmodel/stage-c-wt-v2-stage1-pusht-10ep-v2fix2-wandb
```

W&B run sanity:

```text
wandb status: tracking and syncing
trainable params:        977 K
non-trainable params:   22.7 M
optimizer grad tensors: 32
unused parameter check: all tracked parameters received gradients on first backward pass

initial validate/loss_epoch:                  1.048146
initial validate/assignment_pmax_metric:      0.253011
initial validate/decoder_mask_pmax_metric:    0.250747
initial validate/pos_only_recon_delta_metric: -0.031184
initial validate/slot_shuffle_recon_delta:     0.000080
```

Memory profile comparison:

Both runs used:

```text
loader.batch_size=128
num_workers=0
trainer.max_epochs=1
trainer.max_steps=2
limit_train_batches=2
limit_val_batches=1
wandb.enabled=false
external nvidia-smi polling every 0.5s
```

Results:

```text
WT-LeWM v2 Stage 1:
  config: wt_lewm_v2
  peak nvidia-smi process memory: 6868 MiB
  trainable params:                  977,858
  total params:                   23,650,416
  log: /workspace/stable_worldmodel/mem-profile-v2-stage1.log

Original LeWM:
  config: lewm
  peak nvidia-smi process memory: 14190 MiB
  trainable params:              18,034,478
  total params:                  18,034,478
  log: /workspace/stable_worldmodel/mem-profile-original-lewm.log
```

Interpretation:

- v2 Stage 1 being much smaller than original LeWM is expected for this stage.
- Current v2 Stage 1 uses frozen public LeWM as a no-grad teacher path and freezes slot dynamics.
- Therefore it does not store ViT/global/predictor activations for backward.
- It only trains patch projector + temporal slot tokenizer + slot feature decoder.
- Original LeWM trains the ViT encoder, projector, action encoder, and predictor end-to-end, so activation memory is much larger.
- This does not indicate a bug by itself.

Important caveat:

- This memory comparison is for Stage 1 only.
- Stage 2, once slot dynamics are enabled, should use more memory than this Stage-1 run.
- If a later stage claims to train global/path dynamics but still has Stage-1-like memory, that would be suspicious.

## 2026-05-02 16:27 UTC - WT-LeWM v2.1 joint adaptive implementation

Implemented the v2.1 direction from `docs/wt_lewm_v2_1_model_design.md`.

Changed files:

- `module.py`
  - Added `AdaptiveTemporalSlotTokenizer`.
  - Added learned object-slot active gates with coarse refinement, gate scoring, and active-mask refinement.
  - Added `SlotConditionedPatchDecoder`, which decodes global-conditioned slots into absolute patch features, delta patch features, and decoder masks.
- `jepa.py`
  - Added `JointAdaptiveWTJEPA`.
  - The new model uses a trainable dense ViT encoder, projected patch features, adaptive temporal slots, global-slot fusion, joint token prediction, and global+slot planning cost.
- `train.py`
  - Added `wm.type=wt_lewm_v2_1`.
  - Added `joint_adaptive_wtlejepa_v21_forward()`.
  - Losses now include global next-token prediction, active slot next-token prediction, slot Chamfer, current patch reconstruction, next patch prediction, delta patch prediction, adaptive slot count/dup/gate losses, and global/slot/joint SIGReg.
- `config/train/wt_lewm_v2.yaml`
  - Switched the active config from protected/frozen v2 to `wt_lewm_v2_1`.
  - Kept wandb enabled by default.

Static check:

```bash
.venv/bin/python -m py_compile train.py jepa.py module.py
```

Result: passed.

Smoke training command:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=2 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=2 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-d-wt-v21-smoke \
  output_model_name=wt_lewm_v21_smoke
```

Smoke result: success.

Important smoke observations:

```text
model type: JointAdaptiveWTJEPA
trainable params: 12,438,838
first backward: all tracked parameters received gradients
validate/loss_epoch:                 1.771241
validate/global_next_loss_epoch:     0.648138
validate/slot_next_loss_epoch:       0.228818
validate/patch_current_loss_epoch:   0.087344
validate/patch_next_loss_epoch:      0.087483
validate/delta_patch_loss_epoch:     0.018172
validate/sig_global_loss_epoch:      0.914063
validate/sig_slot_loss_epoch:        4.062500
validate/sig_joint_loss_epoch:       5.093750
validate/active_slot_count_mean:     1.653320
validate/assignment_pmax_metric:     0.363074
validate/decoder_mask_pmax_metric:   0.363274
```

Conclusion:

- v2.1 forward/backward is numerically finite in bf16 smoke.
- The trainable encoder, slot tokenizer, decoder, predictor, and gate path all receive gradients.
- Active gates are not collapsed to all-off or all-on at initialization; the mean active object-slot count is about 1.65 out of 3.
- Decoder shortcut diagnostics are weak at initialization, as expected; the pos-only and slot-shuffle deltas should be tracked during real training.

CEM/eval wiring smoke:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
SDL_VIDEODRIVER=dummy MUJOCO_GL=egl .venv/bin/python eval.py \
  --config-name=pusht.yaml \
  policy=stage-d-wt-v21-smoke/wt_lewm_v21_smoke_epoch_1 \
  eval.num_eval=1 \
  eval.goal_offset_steps=5 \
  eval.eval_budget=5 \
  plan_config.horizon=1 \
  plan_config.receding_horizon=1 \
  plan_config.action_block=5 \
  solver.num_samples=2 \
  solver.n_steps=1 \
  solver.topk=1
```

Result: success. This only verifies loading, `get_cost()`, CEM wiring, and video/result writing; the reported 1-episode success is not a performance result.

Formal training started after smoke:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 \
  wandb.enabled=true \
  wandb.config.entity=edward20121127 \
  wandb.config.project=lewm \
  wandb.config.name=wt_lewm_v2_1_joint_adaptive_pusht_10ep_wandb \
  wandb.config.id=stage-d-wt-v21-joint-pusht-10ep-wandb \
  subdir=stage-d-wt-v21-joint-pusht-10ep-wandb \
  output_model_name=wt_lewm_v2_1_joint_adaptive_pusht_10ep_wandb
```

Run metadata:

```text
tmux session: wt_v21_train
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-wandb.log
run dir: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-wandb
```

Startup status:

```text
W&B online run created successfully.
Initial validate/loss: 10.265163
Training started.
First backward: all tracked parameters received gradients.
GPU memory shortly after startup: about 22.5 GiB.
```

Conclusion:

- The formal run is live with wandb enabled.
- Early validation loss is higher than the tiny smoke runs because this formal run uses the default batch size and a different first validation batch.
- No NaN or exception was observed at startup.

## 2026-05-02 16:52 UTC - Pause and restart with explicit step metric

User requested pausing the experiment, adding a step statistic, uploading it to wandb, and restarting.

Actions:

- Stopped the running `tmux` session `wt_v21_train`.
- Added an explicit `current_step_metric` to `joint_adaptive_wtlejepa_v21_forward()` in `train.py`.
- The metric is logged through the existing `metrics_dict` path, so wandb receives:
  - `fit/current_step_metric`
  - `validate/current_step_metric`
- The metric value is `float(self.global_step)` as a tensor on the model device.

First restart attempt:

```text
run id: stage-d-wt-v21-joint-pusht-10ep-step-wandb
status: failed during sanity validation
cause: current_step_metric initially referenced output["loss"] before loss had been created
```

Fix:

```text
current_step_metric now uses emb.device instead of output["loss"].device
```

Successful restarted run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-step2-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-step2-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-step2-wandb.log
run dir: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-step2-wandb
```

Startup verification:

```text
validate/current_step_metric: 0.0
validate/loss: 10.153545
Training started.
First backward: all tracked parameters received gradients.
GPU memory shortly after startup: about 22.5 GiB.
```

## 2026-05-02 21:49 UTC - NaN/loss instability fix and restart

User reported that loss became NaN and requested stopping the experiment, diagnosing, fixing, and restarting.

Actions:

- Stopped the running `wt_v21_train` tmux experiment.
- Checked local run log for `nan`, `NaN`, exceptions, and loss tables.
- The log did not contain a literal NaN before shutdown, but the run had a clear instability risk:
  - early validation loss was dominated by SIGReg;
  - SIGReg was being computed under bf16 autocast through random projections;
  - initial validation SIGReg terms were large, e.g. global about 58.75, slot about 236, joint about 302.

Fixes:

- `module.py`
  - `SIGReg.forward()` now casts `proj` to fp32, replaces non-finite values, clamps extreme values, and samples fp32 projection vectors.
  - Final SIGReg scalar is guarded with `torch.nan_to_num`.
- `train.py`
  - v2.1 SIGReg calls now run inside `torch.autocast(..., enabled=False)`.
  - Added diagnostics:
    - `emb_absmax_metric`
    - `pred_emb_absmax_metric`
    - `patch_feature_absmax_metric`
    - `nonfinite_emb_metric`
    - `nonfinite_pred_emb_metric`
    - `nonfinite_loss_metric`
  - Optimizer loss is guarded with `torch.nan_to_num` after logging the non-finite loss indicator.
- `config/train/wt_lewm_v2.yaml`
  - Reduced v2.1 SIGReg weights:
    - global: `0.09 -> 0.02`
    - slot: `0.01 -> 0.002`
    - joint: `0.002 -> 0.0005`

Smoke test:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=4 \
  +trainer.limit_train_batches=4 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=128 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  subdir=stage-d-wt-v21-nanfix-smoke \
  output_model_name=wt_lewm_v21_nanfix_smoke
```

Smoke result:

```text
status: success
validate/loss: 3.836209 at sanity validation, then 3.471527 after 4 train steps
fit/loss: 3.140966
nonfinite_emb_metric: 0.0
nonfinite_pred_emb_metric: 0.0
nonfinite_loss_metric: 0.0
first backward: all tracked parameters received gradients
```

Restarted formal run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-nanfix-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-nanfix-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-nanfix-wandb.log
run dir: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-nanfix-wandb
```

Startup verification:

```text
validate/loss: 3.545713
validate/nonfinite_emb_metric: 0.0
validate/nonfinite_pred_emb_metric: 0.0
validate/nonfinite_loss_metric: 0.0
Training started.
First backward: all tracked parameters received gradients.
GPU memory shortly after startup: about 22.5 GiB.
```

## 2026-05-02 22:20 UTC - Restore console progress and step timing output

User reported that the v2.1 training console no longer showed the useful old-style
between-epoch validation information, progress context, or per-step timing.

Actions:

- Stopped the previous `stage-d-wt-v21-joint-pusht-10ep-nanfix-wandb` run before restarting.
- Added a `ConsoleProgressCallback` in `train.py` that prints:
  - train epoch start/end with `global_step`
  - validation start/end with `global_step`
  - periodic train step lines with `epoch`, `batch_idx`, `global_step`, `step_time`, samples/sec, loss, and lr
  - periodic validation step lines with `epoch`, `batch_idx`, `global_step`, and `step_time`
- Added W&B timing metrics:
  - `fit/step_time_sec_metric`
  - `fit/samples_per_sec_metric`
  - `validate/step_time_sec_metric`
- Enabled Lightning progress bars and set default console cadence in `config/train/wt_lewm_v2.yaml`:
  - train print every 100 steps
  - validation print every 20 batches

Smoke test:

```bash
export STABLEWM_HOME=/workspace/stable_worldmodel
.venv/bin/python train.py --config-name=wt_lewm_v2 data=pusht \
  wandb.enabled=false \
  trainer.max_epochs=1 \
  +trainer.max_steps=3 \
  +trainer.limit_train_batches=3 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=8 \
  num_workers=0 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  console_log.train_every_n_steps=1 \
  console_log.val_every_n_steps=1 \
  subdir=stage-d-wt-v21-console-smoke \
  output_model_name=wt_lewm_v21_console_smoke
```

Smoke result:

```text
status: success
console output includes [train], [train-step], [validate], and [val-step] lines
step timing and samples/sec are visible in the terminal
W&B timing metric keys are created when W&B logging is enabled
```

## 2026-05-02 22:34 UTC - Gradient norm control and monitoring

User requested explicit grad norm control and W&B monitoring.

Actions:

- Set Lightning gradient clipping to L2 norm clipping:
  - `trainer.gradient_clip_val: 10.0`
  - `trainer.gradient_clip_algorithm: norm`
- Added `GradientNormCallback` to print and log:
  - `fit/grad_norm_pre_clip_metric`
  - `fit/grad_norm_clipped_metric`
  - `fit/grad_clip_coef_metric`
  - `fit/grad_clip_active_metric`
- Console now prints `[grad]` lines with pre-clip norm, clipped norm, clip coefficient, and whether clipping was active.
- SIGReg was tightened to run fully in fp32 under an internal autocast-disabled block, including inputs, buffers, random projection matrix, and trigonometric computations.

Verification:

```text
SIGReg bf16 input test: output dtype is torch.float32 and finite=True
grad clip smoke: max_norm=10 is reflected in [grad] console output
```

Restarted formal run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-gradclip10-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-gradclip10-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-gradclip10-wandb.log
run dir: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-gradclip10-wandb
```

Startup verification:

```text
validate/nonfinite_loss_metric: 0.0
first [grad]: grad_norm_pre_clip=9.62659, clip_coef=1.0000, clip_active=0, max_norm=10
step 100: loss=2.71106, step_time=0.473s, samples/s=270.6, lr=3.589e-06
```

Root-cause status:

```text
The original v2.1 local logs did not contain a literal NaN/Inf traceback or the exact
first NaN step. Therefore the unique root cause is not fully proven from logs.

Strongest suspect:
- SIGReg random-projection/trigonometric computation was effectively running under bf16 autocast.
- Initial v2.1 sanity validation SIGReg terms were very large:
  sig_global ~= 58-59, sig_slot ~= 234-265, sig_joint ~= 310-331.
- There was no grad norm monitor before this fix, so a spike could not be tied to a specific step.

Current mitigation and observability:
- SIGReg is now internally forced to fp32.
- nonfinite emb/pred/loss metrics are logged before loss guarding.
- grad norm, clipped norm, clip coefficient, and clip-active flag are logged to W&B.
```

Follow-up W&B history inspection:

```text
old run: stage-d-wt-v21-joint-pusht-10ep-step2-wandb
last finite logged step: 32599
first NaN logged step: 32649

At step 32649, all inspected shared-branch metrics became NaN together:
- fit/loss
- fit/active_count_loss
- fit/patch_next_loss
- fit/patch_current_loss
- fit/sig_global_loss
- fit/sig_slot_loss
- fit/sig_joint_loss
- fit/gate_next_loss
- fit/assignment_entropy_metric
- fit/assignment_pmax_metric
- fit/decoder_mask_entropy_metric
- fit/decoder_mask_pmax_metric
- fit/active_slot_count_mean_metric
- fit/gate_entropy_metric

Interpretation:
- This pattern is more consistent with an optimizer update corrupting shared model
  state, especially the encoder/slot-tokenizer/gate path, than with one isolated
  loss term becoming NaN.
- The old run had no grad norm or direct gate/assignment nonfinite monitors, so
  the exact tensor that first became non-finite still cannot be proven.
- Added direct monitoring for slot/gate/assignment/decoder-mask/reconstruction
  nonfinite rates and absmax values for the restarted run.
```

Fail-fast loss monitor:

```text
Added per-loss nonfinite monitoring for:
- global_next_loss
- slot_next_loss
- slot_chamfer_loss
- patch_current_loss
- patch_next_loss
- delta_patch_loss
- active_count_loss
- slot_dup_loss
- gate_next_loss
- sig_global_loss
- sig_slot_loss
- sig_joint_loss
- final loss

Logged metrics:
- fit|validate/nonfinite_<loss_name>_metric
- fit|validate/<loss_name>_absmax_metric
- fit|validate/first_nonfinite_loss_index_metric
- fit|validate/nonfinite_any_loss_metric

Behavior:
- If any watched loss is NaN/Inf, training prints a line like:
  [nonfinite-loss] stage=fit global_step=... first=<loss_name> bad_losses=...
- In fit stage, if `nonfinite_monitor.skip_update=true`, the module skips
  `manual_backward` and `optimizer.step`, clears optimizer gradients, and continues.
- If `nonfinite_monitor.fail_fast=true`, it raises `FloatingPointError` instead.
```

Skip-update verification:

```text
normal smoke:
- nonfinite_any_loss_metric=0
- training proceeds with normal [grad] and [train-step] lines

injected NaN smoke with debug_force_nan_step=0:
- printed: [nonfinite-loss] stage=fit global_step=0 first=patch_next_loss bad_losses=patch_next_loss,loss
- printed: [skip-update] global_step=0 batch_idx=0 first_nonfinite_loss_index=4
- global_step stayed at 0 for skipped batches, confirming no optimizer update happened
- fit/nonfinite_patch_next_loss_metric=1
```

Restarted formal skip-on-NaN run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-skipnan-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-skipnan-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-skipnan-wandb.log
```

Startup verification:

```text
validate/first_nonfinite_loss_index_metric: -1.0
validate/nonfinite_any_loss_metric: 0.0
step 100: loss=2.69009, step_time=0.498s, samples/s=257.1
grad step 100: grad_norm_pre_clip=5.31682, clip_active=0, max_norm=10
```

## 2026-05-02 22:31 UTC - Lower slot chamfer weight and restart

User observed that `slot_chamfer_loss` was large and requested lowering:

```yaml
slot_chamfer:
  weight: 0.005
```

Reasoning:

```text
previous validate/slot_chamfer_loss ~= 57.5
previous weight 0.02 -> weighted contribution ~= 1.15
previous validate/loss ~= 3.71

new weight 0.005 makes the same raw scale contribute ~= 0.25-0.33,
so slot matching remains present but no longer dominates early training.
```

Smoke verification:

```text
validate/slot_chamfer_loss: 65.15036
weighted contribution at 0.005: about 0.326
validate/loss: 1.15270
fit step 1 loss: 1.39446
nonfinite_slot_chamfer_loss_metric: 0.0
```

Restarted formal run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-chamfer005-skipnan-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-chamfer005-skipnan-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-chamfer005-skipnan-wandb.log
```

Startup verification:

```text
validate/loss: 2.85766
validate/slot_chamfer_loss: 53.05740
weighted chamfer contribution: about 0.265
first grad norm: 3.48239
step 100 loss: 2.07660
step 100 grad_norm_pre_clip: 6.05468
```

Paused by user:

```text
Stopped run stage-d-wt-v21-joint-pusht-10ep-chamfer005-skipnan-wandb.
The run had reached at least global_step 5600 before shutdown.
Recent loss around pause: about 1.34-1.38.
No skip-update or nonfinite-loss event was observed in the recent log tail.
GPU process was explicitly terminated and GPU compute app list was cleared.
```

Restarted formal run:

```text
tmux session: wt_v21_train
run id: stage-d-wt-v21-joint-pusht-10ep-nantrace-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-d-wt-v21-joint-pusht-10ep-nantrace-wandb
log: /workspace/stable_worldmodel/stage-d-wt-v21-joint-pusht-10ep-nantrace-wandb.log
```

Startup verification:

```text
validate/first_nonfinite_loss_index_metric: -1.0
validate/nonfinite_any_loss_metric: 0.0
step 100: loss=2.71989, step_time=0.498s, samples/s=257.3
grad step 100: grad_norm_pre_clip=6.73938, clip_active=0, max_norm=10
```

## 2026-05-03 00:16 UTC - WT-LeWM v2.2 concept-consistent slots

Implemented the v2.2 concept-consistent slot plan and loss revision:

```text
- wm.type: wt_lewm_v2_2
- object/register slots: 4 + 1
- deterministic slot init with shared slot_id_embedding
- slot identity injected into tokenizer queries, gate predictor, patch decoder, and slot predictor
- planning slot cost defaults to same-index/gate-weighted matching instead of Chamfer
- main optimized losses: global_next, slot_next, patch_next, sig_global, sig_slot, sig_patch_target, slot_budget
- diagnostic-only/zero-weight by default: slot_chamfer, patch_current, delta_patch, gate_next, duplicate, joint SIGReg
- added same-index/Hungarian ratio, slot switch rate, patch health/collapse metrics, active-slot cosine metrics
- kept nonfinite-loss monitor, skip-update behavior, console progress, and grad norm clipping/monitoring at max_norm=10
```

Smoke test:

```text
command: wt_lewm_v2_2 smoke, max_steps=2, batch_size=8, wandb disabled
result: passed train + validation
validate/loss: 2.26029
fit/loss: 2.51648
validate/structured_pred_loss: 0.63662
validate/sig_patch_target_loss: 117.97845
validate/nonfinite_any_loss_metric: 0.0
fit/nonfinite_any_loss_metric: 0.0
same_hungarian_ratio_metric: about 1.000
grad_norm_pre_clip: 4.04 then 3.99, clip_active=0
duplicate optimizer parameter warning: not present after sharing slot_id_embedding by reference
```

Started formal run:

```text
tmux session: wt_v22_train
run id: stage-e-wt-v22-concept-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-concept-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-e-wt-v22-concept-pusht-10ep-wandb.log
```

Startup verification:

```text
validate/loss: 28.85616
validate/structured_pred_loss: 0.70672
validate/sigreg_loss: 28.14944
validate/sig_global_loss: 59.20824
validate/sig_slot_loss: 311.95227
validate/sig_patch_target_loss: 2126.09326
validate/same_hungarian_ratio_metric: 1.000006
validate/patch_target_variance_per_dim_mean_metric: 0.00337
validate/nonfinite_sig_patch_target_loss_metric: 0.0
validate/nonfinite_structured_pred_loss_metric: 0.0
step 100: loss=22.0966, step_time=0.635s, samples/s=201.5
grad step 100: grad_norm_pre_clip=10, grad_norm_clipped=10, max_norm=10
step 200: loss=19.3969, step_time=0.635s, samples/s=201.5
grad step 200: grad_norm_pre_clip=10, grad_norm_clipped=10, max_norm=10
```

Conclusion:

```text
The v2.2 implementation is smoke-test clean and the formal W&B run is active.
No NaN, skip-update, traceback, or duplicate-parameter warning has appeared during startup.
Initial total loss is dominated by SIGReg, especially sig_patch_target_loss; structured prediction itself is in a normal range.
By step 200 the logged training loss has fallen from 22.0966 to 19.3969 while grad norm clipping keeps the update bounded at 10.
This run should be watched for whether the patch SIGReg scale slows structured prediction learning.
```

## 2026-05-03 00:32 UTC - v2.2 risk review fixes and restart

Reviewed the reported implementation risks. Changes made:

```text
1. slot_dim/embed_dim mismatch: correct risk. Added construction-time check in train.py and runtime guard in JointAdaptiveWTJEPA.encode().
2. inactive slot update: correct risk. Slot mask now gates the GRU+MLP writeback, so closed/low-gate slots keep most of their previous state.
3. gate clamp gradient: correct risk. Replaced clamp(sigmoid) with affine bounded sigmoid.
4. train/eval gate mismatch: correct risk. Default v2.2 config now uses soft gates throughout; hard gate remains optional via wm.slot_hard_gate.
5. slot SIGReg active awareness: partial risk. Added active-gate filtering for v2.2 slot SIGReg with fallback when too few active samples exist.
6. patch recon/stat anti-collapse: code already existed, but config had zero weights. Enabled patch_recon_weight=0.001 and patch_stat_weight=0.01.
7. slot budget all-open: config risk. Tightened k_max from 4 to 3 for 4 object slots.
8. planning cost scale: correct risk. Same-index slot planning error now sums over embedding dims, matching global cost scale.
9. old auxiliary losses: config was already correct. Chamfer/current/delta/gate-next/dup/joint SIGReg stay zero-weight metrics by default.
```

Stopped previous run:

```text
run id: stage-e-wt-v22-concept-pusht-10ep-wandb
reached at least global_step 1200
recent loss before stop: 6.98889 at step 1200
no NaN or traceback observed before stopping
```

Smoke verification after fixes:

```text
command: wt_lewm_v2_2 fix smoke, max_steps=2, batch_size=8, wandb disabled
result: passed train + validation
validate/loss: 2.43149
validate/structured_pred_loss: 0.67719
validate/sig_patch_target_loss: 120.81552
validate/sig_patch_recon_loss: 111.50026
validate/patch_stat_loss: 0.14235
validate/active_slot_count_mean_metric: 2.35938
validate/nonfinite_any_loss_metric: 0.0
fit/loss: 2.70577
grad_norm_pre_clip: 4.39 then 4.52, clip_active=0
duplicate optimizer parameter warning: not present
```

Restarted formal run:

```text
tmux session: wt_v22_train
active tmux window: log
run id: stage-e-wt-v22-concept-fixes-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-concept-fixes-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-e-wt-v22-concept-fixes-pusht-10ep-wandb.log
```

Startup verification:

```text
validate/loss: 29.85384
validate/structured_pred_loss: 0.66352
validate/sigreg_loss: 29.19032
validate/sig_patch_target_loss: 2043.45654
validate/sig_patch_recon_loss: 1794.39441
validate/patch_stat_loss: 0.19512
validate/active_slot_count_mean_metric: 2.57422
validate/slot_budget_loss: 0.0
validate/nonfinite_any_loss_metric: 0.0
step 100: loss=23.4066, step_time=0.642s, samples/s=199.5
grad step 100: grad_norm_pre_clip=10, grad_norm_clipped=10, clip_active=1, max_norm=10
```

Conclusion:

```text
The reported issues were mostly valid. The fixed run is active and smoke-test clean.
No NaN, skip-update, traceback, or duplicate-parameter warning has appeared in the new startup.
Patch SIGReg terms dominate the total loss at startup; structured prediction remains in a normal range.
```

## 2026-05-03 00:41 UTC - Rename active count diagnostic to budget range loss

Clarified the v2.2 slot count objective:

```text
- v2.2 no longer optimizes active_count_loss.
- Active slot count is logged as active_count_metric only.
- The optimized count objective is now explicitly named slot_budget_range_loss.
- slot_budget_range_loss = mean(relu(k_min - active_count)^2 + relu(active_count - k_max)^2)
- config adaptive.count_weight set to 0.0 for the v2.2 config to avoid confusion.
- v2.1 forward keeps active_count_loss for backward compatibility, but current wm.type=wt_lewm_v2_2 does not use it.
```

Smoke verification:

```text
command: wt_lewm_v2_2 budgetrange smoke, max_steps=2, batch_size=8, wandb disabled
result: passed train + validation
active_count_loss in log: absent
validate/active_count_metric: 2.51563 then 2.5
validate/slot_budget_range_loss: 0.0
validate/nonfinite_slot_budget_range_loss_metric: 0.0
validate/loss: 2.62356
fit/loss: 2.89935
grad_norm_pre_clip: 5.12 then 5.26, clip_active=0
```

Restarted clean formal run:

```text
tmux session: wt_v22_train
active tmux window: log
run id: stage-e-wt-v22-budgetrange-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-budgetrange-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-e-wt-v22-budgetrange-pusht-10ep-wandb.log
```

Startup verification:

```text
active_count_loss in log: absent
validate/active_count_metric: 2.35940
validate/slot_budget_range_loss: 0.0
validate/nonfinite_slot_budget_range_loss_metric: 0.0
validate/nonfinite_any_loss_metric: 0.0
validate/structured_pred_loss: 0.68104
validate/loss: 34.51793
grad step 0: grad_norm_pre_clip=10, grad_norm_clipped=10, clip_active=0
step 100: loss=26.7148, step_time=0.678s, samples/s=188.8
grad step 100: grad_norm_pre_clip=10, grad_norm_clipped=10, clip_active=0
```

## 2026-05-03 15:00 UTC - v2.2 training performance cleanup and resume

Reason:

```text
The v2.2 run was slower and used more memory than the LWM baseline. The main
avoidable costs were training-time diagnostic decoders and SIGReg diagnostics
that do not contribute gradients.
```

Changes:

```text
- Metric-only SIGReg diagnostics now run only during validation:
  sig_patch_recon_loss_metric, sig_joint_loss_metric.
- Pos-only and slot-shuffle decoder anti-shortcut tests now run only during
  validation.
- During fit, when patch_current.weight=0, JointAdaptiveWTJEPA skips the
  current-frame slot decoder and keeps only the next-token prediction decoder.
- Patch SIGReg workload reduced:
  patch_num_patches: 32 -> 16
  num_proj: 1024 -> 512
- Added torch.set_float32_matmul_precision("high").
- SIGReg no longer forces float32 at the training call sites and keeps CUDA
  half/bfloat16 compute where autocast provides it.
```

Verification:

```text
py_compile train.py module.py jepa.py: passed
CUDA bf16 SIGReg sanity: finite, output dtype bfloat16
```

Resume status:

```text
Stopped the pre-optimization process after epoch 3 checkpoint was written.
Resumed from:
/workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/wt_lewm_v2_2_sigreg_light_pusht_10ep_wandb_weights.ckpt

W&B run id: stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
W&B run URL: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
Optimized resume log:
/workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb_optimized_resume.log
```

Observed after optimized resume:

```text
restore: global_step=41799, validation epoch=3 completed, training resumed at epoch=4
step 41900: step_time=0.440s, samples/s=290.6, loss=0.355381
step 42000: step_time=0.438s, samples/s=292.6, loss=0.349764
step 42100: step_time=0.442s, samples/s=289.6, loss=0.332953
GPU memory during optimized fit: about 20.5 GiB / 46.1 GiB

Previous pre-optimization epoch-3 fit was around 0.55s per logged step
(about 232 samples/s). The optimized path is now around 0.44s per logged
step (about 290 samples/s), roughly a 20% step-time improvement.
```

## 2026-05-03 16:48 UTC - Increase patch reconstruction supervision

Reason:

```text
Validation visualization showed current recon and predicted next patch features
were still weak/noisy. To make the decoder and patch prediction learn more
directly, patch reconstruction weights were increased after epoch 4 validation
finished.
```

Config change:

```text
loss.patch_current.weight: 0.0 -> 0.3
loss.patch_next.weight: 0.1 -> 0.3
```

Resume:

```text
Stopped the previous process after epoch 4 validation and checkpoint save.
Resumed from:
/workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/wt_lewm_v2_2_sigreg_light_pusht_10ep_wandb_weights.ckpt

W&B run id: stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
W&B URL: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
Log:
/workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb_patchcur03_patchnext03_resume.log
```

Startup verification:

```text
Restored all states from weights checkpoint.
validate epoch=4/10 completed at global_step=55732.
train epoch=5/10 started at global_step=55732.
first logged step: global_step=55800, loss=0.500163,
structured=0.3722, sigreg=0.1279, grad_norm=1.67735, clipping=off.
```

## 2026-05-03 18:38 UTC - WT-LeWM v2.3 EUPE ViT-T/16 implementation and launch

User requested stopping the current model training and implementing v2.3 from
`docs/wt_lewm_v2_3_eupe_vitt16_plan.md`, using EUPE code from
`third_party/EUPE`.

Paused:

```text
Stopped the active v2.2 process in tmux session wt_v22_train.
Last observed v2.2 run:
stage-e-wt-v22-sigreg-light-pusht-10ep-wandb_patchcur03_patchnext03_resume.log
```

Implemented:

```text
- Added EUPEViTWrapper around EUPE ViT models, returning a HF-style
  last_hidden_state = [cls, patch_tokens].
- Added FeatureAdaptor:
  LayerNorm -> Linear -> GELU -> Linear -> LayerNorm.
- Added wm.type=wt_lewm_v2_3_eupe branch in train.py.
- Added config/train/wt_lewm_v2_3.yaml:
  img_size=256, patch_size=16, EUPE ViT-T/16 frozen,
  6 object slots + 1 register slot, batch_size=64.
- Used HuggingFace EUPE ViT-T weights:
  https://huggingface.co/facebook/EUPE-ViT-T/resolve/main/EUPE-ViT-T.pt
  because the fbaipublicfiles URL in the upstream EUPE hub returned HTTP 403.
- Kept EUPE base frozen and run under no_grad; adaptor and WT-LeWM backend are
  trainable.
- Fixed v2.2/v2.3 forward so patch_current.weight > 0 now really enters
  structured_pred_loss instead of only logging patch_current_loss_metric.
- Switched predicted gate decoding to model.predict_gate(), so it uses the
  affine sigmoid path rather than clamp(sigmoid).
- Added active patch_recon SIGReg and patch_stat loss support when their
  weights are nonzero.
```

Verification:

```text
py_compile train.py module.py jepa.py: passed
git diff --check: passed
EUPE wrapper forward @256:
  hidden: (2, 257, 192)
  adapted: (2, 257, 192)
  EUPE requires_grad: False

Smoke command:
  wt_lewm_v2_3, max_steps=2, batch_size=4, wandb disabled

Smoke result:
  passed train + validation
  EUPE base frozen params: 5,492,160
  trainable backend params: 6,430,454
  validate/loss: 0.16046
  validate/structured_pred_loss: 0.14405
  validate/sigreg_loss: 0.01641
  validate/nonfinite_any_loss_metric: 0.0
```

SIGReg adjustment:

```text
The first formal v2.3 run showed SIGReg still dominating early training:
  step 300: structured=0.09843, sigreg=0.1649

Stopped that early run and restarted a clean run with lighter SIGReg:
  global_weight: 0.001 -> 0.0003
  slot_weight: 0.0001 -> 0.00003
  patch_target_weight: 0.0001 -> 0.00003
  patch_recon_weight: 0.00003 -> 0.00001
  patch_stat_weight: 0.001 -> 0.0003
```

Current formal run:

```text
tmux session: wt_v23_train
tmux log window: wt_v23_train:log
run id: stage-f-wt-v23-eupe-vitt16-frozen-siglight-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-f-wt-v23-eupe-vitt16-frozen-siglight-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-f-wt-v23-eupe-vitt16-frozen-siglight-pusht-10ep-wandb.log
```

Startup verification:

```text
EUPE load: missing keys []
EUPE unexpected keys: projection heads only, ignored by strict=False
validate epoch=1/10 completed at global_step=0
train epoch=1/10 started
step 100: loss=0.202863, structured=0.1376, sigreg=0.06524, grad_norm=1.1687
step 200: loss=0.180196, structured=0.1101, sigreg=0.07013, grad_norm=0.4991
step 300: loss=0.170083, structured=0.1102, sigreg=0.05986, grad_norm=0.4728
GPU memory: about 5.25 GiB / 46.1 GiB
```

## 2026-05-03 - v2.2 eval visualization at epoch 2

User asked to inspect validation visualizations before continuing training. The run was allowed to finish epoch 2 naturally, then paused after the epoch 2 checkpoint was written.

```text
run id: stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
epoch 2 checkpoint global_step: 27866
weights ckpt: /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/wt_lewm_v2_2_sigreg_light_pusht_10ep_wandb_weights.ckpt
```

Added validation visualization panels in `train.py`:

```text
- slot identity panel: RGB frames, tokenizer assignment maps, decoder mask maps, gate curves/bars, slot centers, slot cosine matrix
- prediction panel: current/next/goal RGB, target/predicted feature PCA, next error, target/predicted delta norm, delta error, focal weight, current recon error
- decoder shortcut panel: normal decoder, pos-only decoder, slot-shuffle decoder and error differences
```

Validation-only visualization test:

```text
result: passed
validate/loss: 3.76352
W&B upload: passed, same run id, logged at step 27866
local files:
- /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/visualizations/epoch_2_end_step_27866_batch_0_sample_0_slot_identity.png
- /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/visualizations/epoch_2_end_step_27866_batch_0_sample_0_prediction.png
- /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb/visualizations/epoch_2_end_step_27866_batch_0_sample_0_decoder_shortcut.png
```

Training resumed only after the user confirmed to continue:

```text
tmux session: wt_v22_train
active tmux window: log
resume log: /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb_resumed_after_evalviz.log
restored from: wt_lewm_v2_2_sigreg_light_pusht_10ep_wandb_weights.ckpt
restore point: global_step=27866
first resumed train step: epoch=3/10, global_step=27900, loss=0.919066, grad_norm=2.98655, clipping=off
```

## 2026-05-03 07:31 UTC - Restarted without gradient clipping

Reason:

```text
The clipped run was not converging satisfactorily. User requested no grad norm
restriction and a restart.
```

Changes:

```text
- trainer.gradient_clip_val: null
- grad_control.max_norm: null
- GradientNormCallback now supports monitor-only mode.
- Raw grad norm is still printed to console and uploaded to W&B as
  fit/grad_norm_metric / fit/grad_norm_pre_clip_metric.
- When clipping is disabled, console output is explicit:
  [grad] ... grad_norm=<value> clipping=off
```

Smoke verification:

```text
command: wt_lewm_v2_2 no-grad-clip smoke, max_steps=2, batch_size=8, wandb disabled
result: passed train + validation
Lightning optimizer summary clip val: None
grad step 0: grad_norm=4.56044, clipping=off
grad step 1: grad_norm=4.57155, clipping=off
validate/loss after smoke: 2.53759
```

Restarted formal run:

```text
tmux session: wt_v22_train
active tmux window: log
run id: stage-e-wt-v22-lossdoc-nogradclip-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-lossdoc-nogradclip-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-e-wt-v22-lossdoc-nogradclip-pusht-10ep-wandb.log
```

Startup / early training verification:

```text
Lightning optimizer summary clip val: None
validate/loss: 33.31221
validate/structured_pred_loss: 0.70105
validate/sigreg_loss: 32.61116
validate/nonfinite_any_loss_metric: 0.0
grad step 0: grad_norm=67.6995, clipping=off
step 100: loss=26.1012, step_time=0.541s, samples/s=236.8, grad_norm=49.7807
step 200: loss=20.6466, step_time=0.584s, samples/s=219.0, grad_norm=96.9934
step 300: loss=19.3505, step_time=0.538s, samples/s=237.9, grad_norm=58.0779
step 400: loss=18.1282, step_time=0.541s, samples/s=236.8, grad_norm=100.461
status: training process alive on GPU; no nonfinite-loss or skip-update observed so far.
```

## 2026-05-03 08:00 UTC - SIGReg loss was dominating; rebalanced and restarted

Observation:

```text
The previous no-grad-clip run was numerically dominated by weighted SIGReg.

Initial validation before rebalancing:
- validate/loss: 33.31221
- validate/structured_pred_loss: 0.70105
- validate/sigreg_loss: 32.61116

Weighted SIGReg decomposition:
- global: 0.09 * 59.54831 ~= 5.36
- slot: 0.005 * 1285.81348 ~= 6.43
- patch_target: 0.01 * 2082.27466 ~= 20.82

Conclusion:
SIGReg accounted for roughly 98% of total loss, so the optimizer was mostly
following distribution regularization rather than next-state prediction.
```

Code / logging changes:

```text
- Added weighted SIGReg components:
  sig_global_weighted_loss
  sig_slot_weighted_loss
  sig_patch_target_weighted_loss
- Added fraction metrics:
  sigreg_loss_fraction_metric
  structured_loss_fraction_metric
  per-component weighted SIGReg fractions
- Console train-step now prints:
  loss, structured, sigreg, sigG, sigS, sigP, budget, lr
```

First rebalancing attempt:

```text
weights:
- global_weight: 0.003
- slot_weight: 0.0001
- patch_target_weight: 0.0001

Formal run:
- run id: stage-e-wt-v22-sigreg-balanced-pusht-10ep-wandb
- W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-sigreg-balanced-pusht-10ep-wandb

Result:
- startup validate/structured_pred_loss: 0.67545
- startup validate/sigreg_loss: 0.51858
- startup sigreg fraction: 43.4%
- step 300: structured=0.3654, sigreg=0.3695

Conclusion:
Much better than 98%, but still too strong for an auxiliary regularizer.
Stopped this run and reduced SIGReg one more step.
```

Current rebalanced run:

```text
weights:
- global_weight: 0.001
- slot_weight: 0.00003
- patch_target_weight: 0.00003

Smoke:
- result: passed train + validation
- validate/structured_pred_loss: 0.66510
- validate/sigreg_loss: 0.01004
- validate/sigreg_loss_fraction_metric: 1.49%
- fit step 2: structured=0.8533, sigreg=0.00918

Formal run:
- tmux session: wt_v22_train
- active tmux window: log
- run id: stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
- W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb
- log: /workspace/stable_worldmodel/stage-e-wt-v22-sigreg-light-pusht-10ep-wandb.log

Startup / early training:
- validate/loss: 0.82861
- validate/structured_pred_loss: 0.67228
- validate/sigreg_loss: 0.15634
- validate/sigreg_loss_fraction_metric: 18.9%
- validate/nonfinite_any_loss_metric: 0.0
- step 100: loss=0.554361, structured=0.4151, sigreg=0.1392
- step 100 weighted SIGReg: sigG=0.03994, sigS=0.03834, sigP=0.06094
- step 100 grad_norm=1.68305, clipping=off

Conclusion:
SIGReg is no longer the dominant term. It remains visible enough to act as a
collapse guard, while structured prediction now drives the objective.
```

## 2026-05-03 00:55 UTC - Loss revision audit: delta patch metric-only

Audited implementation against `docs/wt_lewm_v2_2_loss_revision.md`.

Answer:

```text
Before this cleanup, delta_patch_loss was computed and logged, but its config weight was 0.0, so it did not contribute gradients.
However, the W&B key was still named delta_patch_loss, which made it look like an optimized loss.
```

Changes made to align the implementation with the loss revision:

```text
Optimized v2.2 loss now contains only:
- structured_pred_loss = global_next + slot_next + patch_next
- sigreg_loss = sig_global + sig_slot + sig_patch_target
- slot_budget_range_loss

Metric-only / default-off diagnostics are now logged with *_loss_metric names:
- slot_chamfer_loss_metric
- patch_current_loss_metric
- delta_patch_loss_metric
- gate_next_loss_metric
- slot_dup_loss_metric
- sig_joint_loss_metric
- sig_patch_recon_loss_metric
- patch_stat_loss_metric

Config reset to document defaults for recon/stat regularizers:
- sigreg.patch_recon_weight: 0.0
- sigreg.patch_stat_weight: 0.0
```

Smoke verification:

```text
command: wt_lewm_v2_2 lossdoc smoke, max_steps=2, batch_size=8, wandb disabled
result: passed train + validation
delta_patch_loss bare key: absent
delta_patch_loss_metric: present
validate/loss: 2.62106
validate/structured_pred_loss: 0.66180
validate/sigreg_loss: 1.95926
validate/slot_budget_range_loss: 0.0
fit/loss: 2.85504
grad_norm_pre_clip: 4.74 then 4.43, clip_active=0
```

Restarted formal run:

```text
tmux session: wt_v22_train
active tmux window: log
run id: stage-e-wt-v22-lossdoc-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/stage-e-wt-v22-lossdoc-pusht-10ep-wandb
log: /workspace/stable_worldmodel/stage-e-wt-v22-lossdoc-pusht-10ep-wandb.log
```

Startup verification:

```text
validate/loss: 33.97760
validate/structured_pred_loss: 0.65714
validate/sigreg_loss: 33.32046
validate/sig_patch_target_loss: 2156.00049
validate/sig_patch_recon_loss_metric: 1761.24548
validate/delta_patch_loss_metric: 0.02069
validate/nonfinite_any_loss_metric: 0.0
step 100: loss=25.7375, step_time=0.550s, samples/s=232.6
grad step 100: grad_norm_pre_clip=10, grad_norm_clipped=10, clip_active=0
```

## 2026-05-03 18:47 UTC - WT-LeWM v2.3 EUPE frozen5 / LoRA5 schedule

User requested v2.3 training as one continuous 10-epoch run: first 5 epochs
with EUPE frozen, then last 5 epochs with LoRA adapters enabled.

Implementation:

```text
- Added LoRAQKVLinear for EUPE combined qkv projections.
- Installed LoRA on q/v slices of the last 4 EUPE ViT-T/16 blocks.
- Kept EUPE base weights frozen at all times.
- Added EUPELoRAScheduleCallback:
  - epoch 1-5: LoRA installed but inactive, so EUPE forward uses no grad.
  - epoch 6-10: LoRA active, EUPE forward builds graph only through LoRA.
- Config:
  - wm.lora.enabled: True
  - wm.lora.rank: 4
  - wm.lora.alpha: 8.0
  - wm.lora.layers: last_4
  - wm.lora.start_epoch: 5
```

Verification:

```text
py_compile train.py module.py jepa.py: passed
git diff --check: passed
EUPE-LoRA wrapper check:
  frozen output shape: (1, 257, 192), requires_grad=False
  LoRA-active output shape: (1, 257, 192), requires_grad=True
  LoRA grads present, EUPE base grads absent

2-epoch schedule smoke, with wm.lora.start_epoch=1:
  epoch=1/2 active=False
  epoch=2/2 active=True
  fit/loss epoch1 smoke step: 0.15251
  fit/loss epoch2 smoke step: 0.15702
  validate/loss final: 0.13220
```

Formal run:

```text
tmux session: wt_v23_train
active tmux window: log
run id: wt-v23-eupe-frozen5-lora5-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/wt-v23-eupe-frozen5-lora5-pusht-10ep-wandb
log: /workspace/stable_worldmodel/wt-v23-eupe-frozen5-lora5-pusht-10ep-wandb.log

startup:
  epoch=1/10 active=False start_epoch=5 lora_params=12288
  validate/loss: 0.21458
  validate/structured_pred_loss: 0.14249
  validate/sigreg_loss: 0.07208
  validate/nonfinite_any_loss_metric: 0.0

early train:
  step 100: loss=0.19813 structured=0.1285 sigreg=0.06965 samples/s=303.4
  step 200: loss=0.17103 structured=0.09943 sigreg=0.07160 samples/s=259.1
  step 300: loss=0.16786 structured=0.1036 sigreg=0.06426 samples/s=292.4
  grad clipping: off
```

Note:

```text
The first backward pass reports LoRA parameters as unused. This is expected for
epochs 1-5 because the schedule intentionally keeps LoRA inactive while EUPE is
frozen. The run is single-GPU and continues normally.
```

## 2026-05-03 19:48 UTC - WT-LeWM v2.3 Concept-Query Transformer Adaptor

Stopped the previous v2.3 frozen5/LoRA5 run and updated the model according to
`docs/wt_lewm_v2_3_eupe_vitt16_plan.md`, ignoring the document's staged
experiment schedule as requested. The training schedule remains one 10-epoch run:
first 5 epochs frozen EUPE, last 5 epochs EUPE LoRA active.

Implementation:

```text
- Added ConceptQueryTransformerAdaptor:
  - EUPE cls/patch tokens -> world dim 192
  - sequence = [global token, 7 concept query tokens, 256 patch tokens]
  - 6 non-causal transformer layers, 6 heads, dim_head=32
  - residual adaptor with tanh(res_scale), init 0.1
  - orthogonal concept query initialization, concept_init_scale=1.0
- JointAdaptiveWTJEPA.encode now uses:
  global_init, patch_features, concept_seeds = adaptor(raw_cls, raw_patches)
  slots = slot_tokenizer(patch_features, init_slots=concept_seeds)
- AdaptiveTemporalSlotTokenizer now supports external image-conditioned init slots.
  external_init_mix=0.5 carries the previous slot and mixes in the new concept seed.
- Shared concept query parameter is used as slot identity embedding for tokenizer,
  decoder, predictor, and gate-related paths.
- Added adaptor/concept diagnostics:
  adaptor_res_scale_metric
  adaptor_output_norm_mean/std_metric
  raw_eupe_to_adapted_cosine_metric
  patch_feature_drift_metric
  concept_seed_norm_mean/std_metric
  concept_seed_cosine_offdiag_mean/max_metric
```

Verification:

```text
py_compile train.py module.py jepa.py: passed
git diff --check: passed

Adaptor unit check:
  global_init: (2, 192)
  patch_features: (2, 256, 192)
  concept_seeds: (2, 7, 192)
  tokenizer with init_slots: passed
  concept query grads: present
  adaptor res_scale grad: present

Concept seed init:
  before orthogonal init: offdiag cosine mean ~0.95
  after orthogonal init unit check: offdiag cosine mean ~0.27, max ~0.42
  full EUPE smoke batch: offdiag cosine mean ~0.59, max ~0.64
```

Smoke run:

```text
command: wt_lewm_v2_3, 2 epochs, 1 train batch/epoch, 1 val batch/epoch,
         batch_size=2, wandb disabled, wm.lora.start_epoch=1
result: passed
LoRA schedule smoke:
  epoch=1/2 active=False
  epoch=2/2 active=True
fit/loss epoch1 smoke step: 0.16453
fit/loss epoch2 smoke step: 0.17123
final validate/loss: 0.13997
```

Formal run:

```text
tmux session: wt_v23_train
active tmux window: log
run id: wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb
W&B: https://wandb.ai/edward20121127/lewm/runs/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb
log: /workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb.log

startup:
  epoch=1/10 active=False start_epoch=5 lora_params=12288
  adaptor trainable params: 2,792,449
  validate/loss: 0.21515
  validate/nonfinite_any_loss_metric: 0.0
  validate/adaptor_res_scale_metric: 0.099668
  validate/concept_seed_cosine_offdiag_mean_metric: 0.59766

early train:
  step 100: loss=0.21038 structured=0.1407 sigreg=0.06969 samples/s=239.2
  grad step 100: grad_norm=0.56365, clipping=off
```

Conclusion:

```text
The new v2.3 model now follows the planned Concept-Query Transformer Adaptor
interface instead of the shallow MLP adaptor. Training is healthy at startup.
The concept seed cosine is much better than the collapsed initialization, but
still high enough that it should be monitored during the first epochs.
```

### 2026-05-04 v2.3 EUPE feature diagnostic after pause

Status:

```text
Paused training during epoch 3 after global_step ~= 52000.
Latest complete model object checkpoint used for visualization:
/workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb/wt_lewm_v2_3_cq_adaptor_frozen5_lora5_pusht_10ep_wandb_epoch_2_object.ckpt

W&B run:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb

Uploaded diagnostics at W&B step 52001:
  diagnostics/eupe_adaptor_feature_panel_latest
  diagnostics/eupe_adaptor_delta_panel_latest
  diagnostics/concept_seed_cosine_latest
```

Local files:

```text
/workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb/eupe_feature_visualizations/epoch2_eupe_adaptor_feature_panel.png
/workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb/eupe_feature_visualizations/epoch2_eupe_adaptor_delta_panel.png
/workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb/eupe_feature_visualizations/epoch2_concept_seed_cosine.png
/workspace/stable_worldmodel/wt-v23-cq-adaptor-frozen5-lora5-pusht-10ep-wandb/eupe_feature_visualizations/epoch2_eupe_feature_summary.txt
```

Key numbers:

```text
lora_active: False
adaptor_res_scale_tanh: 0.29160
raw_norm_mean/std: 10.92372 / 0.23863
projected_norm_mean/std: 13.45859 / 0.10193
adapted_norm_mean/std: 13.34343 / 0.28552
adaptor_delta_norm_mean/std: 4.48360 / 0.00914
adapted_projected_cosine_mean/min: 0.94420 / 0.94046
concept_seed_cosine_offdiag_mean/max: 0.80556 / 0.95183
slot_assignment_entropy_mean: 0.23476
active_gate_prob_mean/min/max: 0.56487 / 0.12528 / 0.94437
```

Conclusion:

```text
Raw EUPE patch PCA still contains visible object structure, so the frozen EUPE
frontend itself is not blank. However, after patch projection plus learned
position embedding, and after the concept-query adaptor, the feature PCA is
strongly dominated by smooth absolute-position structure. The adaptor residual
is also spatially smooth and has very low norm variation across patches.

The most concerning signal is concept_seed_cosine_offdiag_mean ~= 0.81 and max
~= 0.95 at epoch 2. Concept seeds are highly similar, which weakens the intended
slot identity separation. This can make v2.3 behave like a mostly positional
patch feature target with weak concept separation, and may explain the observed
"not quite right" behavior.
```

### 2026-05-04 v2.3 EUPE ViT-B feature diagnostic

Change:

```text
Switched config/train/wt_lewm_v2_3.yaml from:
  backbone: eupe_vitt16
  weights: https://huggingface.co/facebook/EUPE-ViT-T/resolve/main/EUPE-ViT-T.pt

to:
  backbone: eupe_vitb16
  weights: https://huggingface.co/facebook/EUPE-ViT-B/resolve/main/EUPE-ViT-B.pt
```

Notes:

```text
The EUPE repository's built-in dl.fbaipublicfiles.com ViT-B URL returned HTTP
403 in this environment, so the official Hugging Face facebook/EUPE-ViT-B
checkpoint was used instead. This was a visualization-only diagnostic. The
v2.3 concept-query adaptor was newly initialized because the epoch 2 ViT-T
checkpoint is not shape-compatible with ViT-B's 768-dim EUPE hidden state.
```

W&B:

```text
https://wandb.ai/edward20121127/lewm/runs/wt-v23-eupe-vitb16-feature-viz
```

Local files:

```text
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_init_adaptor_feature_panel.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_init_adaptor_delta_panel.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_init_concept_seed_cosine.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_init_feature_summary.txt
```

Key numbers:

```text
backbone: eupe_vitb16
hidden_dim/world_dim: 768 / 192
adaptor_trained: False
raw_norm_mean/std: 17.48000 / 0.72236
projected_norm_mean/std: 13.85831 / 0.01957
adapted_norm_mean/std: 14.87326 / 0.02707
adaptor_delta_norm_mean/std: 1.38104 / ~0.0
adapted_projected_cosine_mean/min: 0.99787 / 0.99763
concept_seed_cosine_offdiag_mean/max: 0.61051 / 0.63194
```

Conclusion:

```text
Raw EUPE ViT-B patch PCA preserves clear object/background structure on the
same validation sample. Compared with the trained ViT-T diagnostic, the raw
feature map looks at least as usable as a patch target, and the raw norm has
more spatial variation.

The initial adaptor output is almost identical to projected+position features
(cosine ~= 0.998) because the residual scale is still the initialization value
and the adaptor is untrained. Therefore the position-dominated init adaptor PCA
is not evidence against ViT-B; it only confirms that the adaptor must be trained
before judging v2.3 slot behavior.

The initial concept seed cosine off-diagonal mean is ~= 0.61, lower than the
trained ViT-T epoch-2 value (~= 0.81), but these are not directly comparable
because ViT-B here has not been trained yet.
```

### 2026-05-04 EUPE image transform check

Question:

```text
Do training images use the same transform as the EUPE README example?
```

Finding:

```text
Before this change, training used:
  ToImage -> ToDtype(float32, scale=True) -> ImageNet Normalize -> Resize(size=img_size)

This was close but not exactly the EUPE README order. The project now uses the
official order in both utils.py and eval.py:
  ToImage -> Resize((img_size, img_size), antialias=True)
  -> ToDtype(float32, scale=True) -> ImageNet Normalize
```

Smoke test:

```text
Transformed PushT sample shape: [4, 3, 256, 256]
dtype: float32
min/max/mean/std: -1.00479 / 2.64000 / 2.32385 / 0.42218
```

Re-run diagnostic:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-eupe-vitb16-feature-viz

Local files:
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_exact_transform_init_adaptor_feature_panel.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_exact_transform_init_adaptor_delta_panel.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_exact_transform_init_concept_seed_cosine.png
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-feature-viz/eupe_vitb16_exact_transform_init_feature_summary.txt
```

Key numbers:

```text
raw_norm_mean/std: 17.47978 / 0.72048
projected_norm_mean/std: 13.85806 / 0.02021
adapted_norm_mean/std: 14.92664 / 0.02933
adapted_projected_cosine_mean/min: 0.99815 / 0.99787
concept_seed_cosine_offdiag_mean/max: 0.60294 / 0.65047
```

Conclusion:

```text
Exact EUPE preprocessing does not materially change the raw EUPE-B PCA on this
PushT sample. The unsatisfying PCA view is therefore unlikely to be caused by a
missing ImageNet normalization or resize order mismatch. The raw patch feature
still carries object/background structure, but single-image PCA is dominated by
large smooth spatial/background factors. The untrained adaptor remains almost
identical to projected+position features, so trained-adaptor diagnostics are
needed before judging v2.3 behavior.
```

### 2026-05-04 diffusion VAE image compression diagnostic

Goal:

```text
Independent of v2.3, test a diffusion-model VAE as an image-to-feature-map
compressor and visualize original image, latent feature map, reconstruction,
and reconstruction error.
```

Implementation:

```text
Added scripts/visualize_diffusion_vae.py
Model: stabilityai/sd-vae-ft-mse
Library: diffusers AutoencoderKL
Input preprocessing: uint8 RGB -> resize 256 -> float [0, 1] -> VAE range [-1, 1]
Latent: posterior.mode() * scaling_factor
Decode: vae.decode(latent / scaling_factor)
```

Environment note:

```text
diffusers 0.38.0 did not import with the current torch 2.4 build because of a
custom-op schema issue. Downgraded to diffusers 0.32.2, which imports
AutoencoderKL correctly in this environment.
```

Outputs:

```text
/workspace/stable_worldmodel/diffusion_vae_visualizations/sd_vae_ft_mse_pusht_original_latent_recon.png
/workspace/stable_worldmodel/diffusion_vae_visualizations/sd_vae_ft_mse_pusht_summary.txt
/workspace/stable_worldmodel/diffusion_vae_visualizations/sd_vae_ft_mse_pusht_tensors.pt
```

Key numbers:

```text
image_shape: (3, 3, 256, 256)
latent_shape: (3, 4, 32, 32)
scaling_factor: 0.18215
frame 0 PSNR: 39.49 dB
frame 2 PSNR: 39.24 dB
frame 3 PSNR: 39.78 dB
latent_mean/std: 0.62837 / 1.20021
```

Conclusion:

```text
The Stable Diffusion VAE reconstructs PushT frames cleanly while producing a
compact 4-channel 32x32 latent feature map. The latent PCA and norm maps show
clear foreground/object structure and are much easier to interpret than the
raw EUPE patch PCA diagnostics. This diagnostic is independent of the current
v2.3 model and can be used as a baseline for image-compression-style features.
```

### 2026-05-04 v2.3 EUPE ViT-B training start

Status:

```text
Started a new v2.3 EUPE ViT-B training run. This is not a checkpoint resume
from the previous ViT-T run, because the old ViT-T checkpoint is not
shape-compatible with the current ViT-B backbone hidden dim.
```

Run:

```text
tmux session: wt_v23_vitb_train
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-eupe-vitb16-cq-adaptor-frozen5-lora5-pusht-10ep-wandb
local log:
/workspace/stable_worldmodel/wt-v23-eupe-vitb16-cq-adaptor-frozen5-lora5-pusht-10ep-wandb.log
```

Config highlights:

```text
backbone: eupe_vitb16
weights: https://huggingface.co/facebook/EUPE-ViT-B/resolve/main/EUPE-ViT-B.pt
image transform: EUPE order, resize before ImageNet normalize
batch_size: 128
max_epochs: 10
LoRA schedule: frozen EUPE for epochs 1-5, LoRA from epoch 5
grad clipping: off
```

Startup check:

```text
Model parameters: 117.95M total, 32.28M trainable at epoch 1
Initial validation loss: 1.786
Initial validation structured/sigreg split: 1.645 / 0.141
First backward grad_norm: 6.94656
Step 100:
  loss=1.19882
  structured=1.066
  sigreg=0.1332
  samples/s=132.8
  grad_norm=5.28442
```

Conclusion:

```text
ViT-B batch_size=128 starts successfully without OOM on the 46GB GPU. Training
is much slower than ViT-T but stable at startup.
```

### 2026-05-04 v2.3 ViT-T dual reconstruction head

Status:

```text
Stopped the previous ViT-B experiment and switched v2.3 back to EUPE ViT-T.
The slot-conditioned patch decoder now emits an extra reconstruction output:

1. adaptor patch feature recon/delta, used by the existing patch_current and
   patch_next objectives;
2. raw EUPE patch feature recon, supervised by raw_patch_current/raw_patch_next.

Because the decoder output shape changed, this run starts from scratch rather
than resuming an older v2.3 checkpoint.
```

Code/config changes:

```text
module.py:
  SlotConditionedPatchDecoder returns (recon, delta_recon, raw_recon, masks)
  when aux_output_dim > 0.

jepa.py:
  JointAdaptiveWTJEPA.encode stores raw_patch_features from EUPE hidden[:, 1:]
  before the adaptor, and stores slot_raw_recon when decode_current is enabled.

train.py:
  v2.2/v2.3 forward now logs and trains raw_patch_current_loss and
  raw_patch_next_loss, and monitors their nonfinite status.

config/train/wt_lewm_v2_3.yaml:
  backbone: eupe_vitt16
  weights: https://huggingface.co/facebook/EUPE-ViT-T/resolve/main/EUPE-ViT-T.pt
  patch_current.weight: 0.3
  patch_next.weight: 0.3
  raw_patch_current.weight: 0.01
  raw_patch_next.weight: 0.01
  batch_size: 128
```

Smoke test:

```text
Command:
STABLEWM_HOME=/workspace/stable_worldmodel .venv/bin/python train.py \
  --config-name=wt_lewm_v2_3 wandb.enabled=false \
  subdir=wt-v23-vitt-dual-recon-smoke \
  output_model_name=wt_v23_vitt_dual_recon_smoke \
  trainer.max_epochs=2 +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 \
  eval_visualization.enabled=false loader.batch_size=2 loader.num_workers=0 \
  loader.persistent_workers=false loader.prefetch_factor=null

Result:
passed, exit code 0. The smoke test completed sanity validation, tiny training,
validation, and checkpoint save.
```

New training run:

```text
tmux session:
wt_v23_vitt_dual_recon_train

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-vitt16-dual-recon-raw001-frozen5-lora5-pusht-10ep-wandb

local log:
/workspace/stable_worldmodel/wt-v23-vitt16-dual-recon-raw001-frozen5-lora5-pusht-10ep-wandb.log
```

Startup check:

```text
Model: EUPE ViT-T, 14.43M total params, 8.94M trainable at epoch 1.
LoRA schedule: epoch 1/10 active=False, start_epoch=5.
Initial validation:
  raw_patch_current_loss=0.271604
  raw_patch_next_loss=0.273857
  nonfinite_raw_patch_current_loss_metric=0
  nonfinite_raw_patch_next_loss_metric=0
  structured_pred_loss=0.463710
  sigreg_loss=0.141949
  loss split: structured 76.56%, sigreg 23.44%
First backward:
  grad_norm=0.962848, clipping=off
Step 100:
  loss=0.581718
  structured=0.4378
  sigreg=0.1439
  samples/s=191.0
  grad_norm=0.663444
GPU memory around step 100:
  24.6GB / 46.1GB
```

Conclusion:

```text
The dual reconstruction path is live in training and validation. Raw EUPE patch
reconstruction is weighted lightly (0.01) while adaptor patch reconstruction
remains the main dense feature objective.
```

### 2026-05-04 v2.3 linear raw EUPE reconstruction head

Reason:

```text
The first dual-reconstruction implementation appended the raw EUPE feature
output to the slot decoder's large per-patch/per-slot final projection. With
batch_size=128 this raised frozen-stage memory to about 24.6GB and reduced
throughput to about 191 samples/s at step 100.
```

Change:

```text
Stopped the monolithic dual-recon run at epoch 0, about 478/13933 steps. No
checkpoint was saved.

SlotConditionedPatchDecoder now keeps the main decoder output at:
  adaptor_patch_recon, delta_recon, mask_logits

The raw EUPE reconstruction is produced by a lightweight post-aggregation
linear head:
  raw_eupe_recon = Linear(adaptor_patch_recon)

This avoids materializing raw EUPE output over the full (B,T,N,K,D) decoder
tensor.
```

Smoke test:

```text
Command:
STABLEWM_HOME=/workspace/stable_worldmodel .venv/bin/python train.py \
  --config-name=wt_lewm_v2_3 wandb.enabled=false \
  subdir=wt-v23-vitt-linear-raw-smoke \
  output_model_name=wt_v23_vitt_linear_raw_smoke \
  trainer.max_epochs=2 +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 \
  eval_visualization.enabled=false loader.batch_size=2 loader.num_workers=0 \
  loader.persistent_workers=false loader.prefetch_factor=null

Result:
passed, exit code 0. Tiny train/validation/checkpoint flow completed.
Trainable params dropped from about 8.936M to about 8.875M.
```

LoRA memory test:

```text
Config override:
wm.lora.start_epoch=0
loader.batch_size=128
trainer.max_epochs=2
limit_train_batches=2
limit_val_batches=1

Result:
LoRA active from epoch 1/2.
Peak sampled GPU memory: 27451 MiB.
raw_patch_next_loss stayed finite; first grad_norm=0.954912.
```

Restarted training:

```text
tmux session:
wt_v23_vitt_linear_raw_train

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-vitt16-dual-recon-linearraw001-frozen5-lora5-pusht-10ep-wandb

local log:
/workspace/stable_worldmodel/wt-v23-vitt16-dual-recon-linearraw001-frozen5-lora5-pusht-10ep-wandb.log
```

Startup check:

```text
Model: EUPE ViT-T, 14.37M total params, 8.87M trainable at epoch 1.
LoRA schedule: epoch 1/10 active=False, start_epoch=5.
Initial validation:
  raw_patch_next_loss=0.259330
  nonfinite_raw_patch_next_loss_metric=0
First backward:
  grad_norm=0.970175, clipping=off
Step 100:
  loss=0.590506
  structured=0.4495
  sigreg=0.141
  samples/s=216.8
  grad_norm=0.647489
GPU memory around step 100:
  23857 MiB / 46068 MiB
```

Conclusion:

```text
The linear raw head reduced frozen-stage memory by about 0.75GB and improved
step-100 throughput from about 191 to 217 samples/s in the observed startup
window. LoRA-on memory is still materially higher, about 27.45GB peak in the
short test, so the planned frozen-first schedule remains useful.
```

## 2026-05-04 WT-LeWM v2.3 patch learning fix, Stage B

Changes implemented from `docs/wt_lewm_v2_3_patch_learning_fix_plan.md`:

```text
1. Replaced multiplicative patch focal regression with additive focal SmoothL1
   plus weighted cosine feature loss and detailed focal diagnostics.
2. Added EMA target adaptor. Online adaptor still drives tokenizer/state; EMA
   adaptor supplies `target_patch_features` for patch reconstruction targets.
3. Split raw EUPE, online adapted, and EMA target patch features in outputs and
   validation visualizations.
4. Added teacher-forced next decoder path:
   D(g_{t+1}, S_{t+1}) -> P_{t+1}.
5. Added feature sanity, teacher-forced next, prediction, slot identity, and
   shortcut visualization panels.
6. Switched `config/train/wt_lewm_v2_3.yaml` to Stage B current-recon-only:
   LoRA off, patch_current.weight=1.0, patch_next/patch_tf_next/raw/delta/slot
   budget off, additive focal w_max=8, cosine_weight=0.5, EMA tau=0.996.
```

Smoke test:

```text
Command:
STABLEWM_HOME=/workspace/stable_worldmodel .venv/bin/python train.py \
  --config-name=wt_lewm_v2_3 wandb.enabled=false \
  subdir=wt-v23-patchfix-stageb-smoke \
  output_model_name=wt_lewm_v2_3_patchfix_stageb_smoke \
  trainer.max_epochs=2 +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 \
  loader.batch_size=2 loader.num_workers=0 loader.persistent_workers=false \
  loader.prefetch_factor=null eval_visualization.enabled=true \
  eval_visualization.include_sanity=true

Result:
passed, exit code 0. Train/validation/checkpoint flow completed.
15 visualization PNGs were saved under:
/workspace/stable_worldmodel/wt-v23-patchfix-stageb-smoke/visualizations
```

Stage B training:

```text
tmux session:
wt_v23_patchfix_stageb

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-patchfix-stageb-current-ema-vitt16-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v23-patchfix-stageb-current-ema-vitt16-pusht-wandb.log
```

Startup observations:

```text
Model: EUPE ViT-T, LoRA disabled, EMA target adaptor enabled.
Trainable params: 8.862M.
Initial GPU memory during training: about 19.5GB, GPU util 99%.
First backward: grad_norm=1.33625, clipping=off.
Step 100:
  loss=2.72459
  structured=0.9013
  sigreg=1.823
  samples/s=179.9
  grad_norm=1.27977
Step 200:
  loss=2.22638
  structured=0.5925
  sigreg=1.634
  samples/s=206.5
  grad_norm=1.20518
```

Early conclusion:

```text
The patch-fix Stage B path is runnable and finite. The current reconstruction
loss is decreasing in the first 200 steps, while SIGReg is still the dominant
component because this diagnostic config intentionally raises patch target/stat
regularization. The decisive check is epoch-level validation visualization:
current recon should become visually aligned with EMA target PCA before moving
to teacher-forced-next or predicted-next stages.
```

### 2026-05-04 17:36 UTC - v2.3 Stage B early stop

Decision:

```text
Stopped the current Stage B experiment early after epoch 3 validation.
The run had entered epoch 4 for one train batch, but the clean checkpoint and
visualizations are from epoch 3 at global_step=41799.
```

Evidence:

```text
Checkpoint saved:
/workspace/stable_worldmodel/wt-v23-patchfix-stageb-current-ema-vitt16-pusht-wandb/wt_lewm_v2_3_patchfix_stageb_current_ema_vitt16_epoch_3_object.ckpt

Latest W&B/local run:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-patchfix-stageb-current-ema-vitt16-pusht-wandb
/workspace/stable_worldmodel/wt-v23-patchfix-stageb-current-ema-vitt16-pusht-wandb.log

Train-step log summaries:
epoch 1 structured: avg=0.14385, first10=0.39575, last10=0.11064
epoch 2 structured: avg=0.11460, first10=0.10575, last10=0.11082
epoch 3 structured: avg=0.10544, first10=0.11551, last10=0.09656

epoch 1 total loss: avg=2.09719
epoch 2 total loss: avg=2.33381
epoch 3 total loss: avg=2.34294

epoch 3 sigreg stayed dominant:
sigreg avg=2.23752, sig_patch_target weighted avg around 2.10.
```

Conclusion:

```text
The useful trainable current-reconstruction term improved quickly in early
epoch 1, then mostly plateaued around 0.10-0.11. Validation visualizations at
epochs 2 and 3 still show weak object/contact reconstruction: target EMA patch
PCA has object structure, but teacher-forced/current decoded features remain
too blob-like and error stays concentrated on the object/contact region.

This is not a good Stage B pass. Do not advance blindly to Stage C dynamics.
Next step should be a smaller diagnostic change to the Stage B objective or
decoder/adaptor path, then rerun from a fresh config.
```

### 2026-05-04 17:58 UTC - v2.3 Q-Former no-slot diagnostic started

Change:

```text
Added a qformer representation mode for v2.3:
- adaptor concept/query tokens are used directly as state tokens;
- AdaptiveTemporalSlotTokenizer / gate refinement is bypassed;
- decoder can be switched to PatchQueryCrossAttentionDecoder;
- EUPE remains frozen, LoRA disabled, patch target remains EMA adaptor.
```

Run:

```text
tmux:
wt_v23_qformer_1ep

watcher:
wt_v23_qformer_watcher

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v23-qformer-crossattn-stageb-1ep-vitt16-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v23-qformer-crossattn-stageb-1ep-vitt16-pusht-wandb.log

status file:
/workspace/stable_worldmodel/wt-v23-qformer-crossattn-stageb-1ep-vitt16-pusht-wandb/QFORMER_WATCHER_STATUS.md
```

Config override:

```text
trainer.max_epochs=1
wm.representation=qformer
wm.num_queries=8
wm.num_object_slots=8
wm.num_register_slots=0
wm.decoder.type=patch_query_cross_attention
wm.decoder.depth=1
wm.decoder.include_global=true
wm.freeze_eupe=true
wm.lora.enabled=false
loss.sigreg.patch_target_weight=0.0
```

Early train signal:

```text
step 100: loss=0.653862 structured=0.3967 sigreg=0.2572 grad_norm=0.46384 samples/s=240.5
step 200: loss=0.497167 structured=0.3184 sigreg=0.1788 grad_norm=0.404283 samples/s=265.0
step 300: loss=0.442230 structured=0.2762 sigreg=0.1660 grad_norm=0.510013 samples/s=265.0
step 400: loss=0.419517 structured=0.2413 sigreg=0.1782 grad_norm=0.351891 samples/s=266.8
```

Preliminary conclusion:

```text
The no-slot Q-Former + patch-query cross-attention decoder branch has much
better early current-reconstruction convergence than the previous adaptive-slot
Stage B run. Previous slot Stage B had structured=0.9013 at step 100 and
structured=0.5925 at step 200; this run reaches 0.3967 and 0.3184 at the same
steps. This strongly suggests the earlier failure is tied to the slot/decoder
bottleneck rather than frozen EUPE or the EMA target alone.

Need to wait for full epoch-1 validation visualizations before deciding whether
to keep this path, add slot-like constraints back, or reduce global shortcut.
```

### 2026-05-04 19:03 UTC - v2.4 query dynamics run started

Change:

```text
Defined WT-LeWM v2.4 as the no-slot query-state branch:
- abandoned AdaptiveTemporalSlotTokenizer/gates for this run;
- adaptor concept/query tokens are used directly as state tokens;
- patch decoder is PatchQueryCrossAttentionDecoder;
- dynamics losses are enabled: global_next, query_next, patch_tf_next,
  patch_next, and delta_patch;
- EUPE is not used. The encoder is the previous LWM ViT-tiny path from
  spt.backbone.utils.vit_hf(pretrained=False);
- target patch features come from the EMA target adaptor.
```

Config:

```text
config/train/wt_lewm_v2_4.yaml
trainer.max_epochs=10
loader.batch_size=128
wm.type=wt_lewm_v2_4
wm.representation=qformer
wm.num_queries=8
wm.decoder.type=patch_query_cross_attention
loss.patch_current.weight=0.3
loss.patch_tf_next.weight=0.3
loss.patch_next.weight=0.3
loss.delta_patch.weight=0.05
```

Smoke test:

```text
Passed a 2-train-batch / 1-val-batch smoke run with visualization enabled.
Artifacts:
/workspace/stable_worldmodel/wt-v24-query-dyn-smoke
```

Formal run:

```text
tmux train session:
wt_v24_train

watcher:
wt_v24_watcher

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v24-query-dynamics-vit-tiny-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb.log

status file:
/workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/V24_WATCHER_STATUS.md
```

Early signal:

```text
step 0: grad_norm=3.69471, clipping=off
step 100: loss=1.15942 structured=0.749 sigreg=0.4104 grad_norm=2.01166 samples/s=192.5
```

Notes:

```text
The run is finite and training is progressing. Early validation target patch
features are still very position-like/correlated because this version starts
from the old randomly initialized LWM ViT path instead of pretrained EUPE.
Metric names containing "slot" are legacy labels; in v2.4 they refer to query
tokens. The initial unused-parameter warning is from the old projector module
remaining constructed but unused by the adaptor path; it is not fatal for this
run, but should be cleaned before the next long run.
```

### 2026-05-04 22:05 UTC - v2.4 patch target + anti-shortcut run started

Reason:

```text
The first v2.4 query-dynamics run reached epoch 1 but showed shortcut behavior:
pos-only reconstruction was better than normal reconstruction and query shuffle
barely changed the decoder output. Target patch PCA was visually structured, but
high-dimensional patch geometry was still too correlated for a trustworthy
patch-next signal.
```

Code/config changes:

```text
- Keep v2.4 query path and old LWM ViT-tiny frontend; no external model.
- Make sigreg.patch_target_weight apply to the online patch features during fit;
  EMA target features then inherit this geometry through the target adaptor EMA.
- Set loss.sigreg.patch_target_weight=5e-5.
- Disable decoder global context: decoder.include_global=false,
  global_context_scale=0.0.
- Remove decoder patch-query residual shortcut with query_residual_scale=0.0.
- Disable decoder slot/query id injection with decoder.slot_id_strength=0.0.
- Add decoder_shortcut loss with weight=0.05, margin=0.05. It penalizes normal
  reconstruction not being better than zero-query or shuffled-query decoding.
- Cleaned unused v2.4 projector/global decoder parameters.
```

Smoke:

```text
Passed 2-train-batch / 1-val-batch smoke:
/workspace/stable_worldmodel/wt-v24-patchtarget-antishortcut-smoke3

The one-batch smoke hit a scheduler division-by-zero edge case from the
limit_train_batches=1 override, not a model issue.
```

Formal run:

```text
tmux train session:
wt_v24_antishortcut

watcher:
wt_v24_antishortcut_watcher

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v24-query-dynamics-patchtarget-antishortcut-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v24-query-dynamics-patchtarget-antishortcut-pusht-wandb.log

status file:
/workspace/stable_worldmodel/wt-v24-query-dynamics-patchtarget-antishortcut-pusht-wandb/V24_ANTISHORTCUT_WATCHER_STATUS.md
```

Initial checks:

```text
All tracked parameters received gradients on the first backward pass.
step 0: grad_norm=3.67341, clipping=off
```


<!-- wt-v24-query-dynamics-watcher-complete -->
## WT-LeWM v2.4 Query Dynamics Watcher

Updated: 2026-05-04 21:59:17 UTC

Status: `interrupted`

Run:
- tmux: `wt_v24_train`
- W&B: https://wandb.ai/edward20121127/lewm/runs/wt-v24-query-dynamics-vit-tiny-pusht-wandb
- local log: `/workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb.log`
- run dir: `/workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb`

Latest scalar snippets:
```text
latest_train: [train-step] epoch=2/10 batch_idx=966 global_step=14900 step_time=0.665s samples/s=192.5 loss=0.414799 structured=0.2734 sigreg=0.1414 sigG=0.052 sigS=0.0282 sigP=0 budget=0 lr=4.883e-05
latest_validate: [validate] epoch=1/10 end global_step=13933
latest_nonfinite_or_skip: none
latest_error: 21:59:15.674 | ERROR   (932519, stable_pretraining.callbacks.cpu_offload) | Exception: KeyboardInterrupt:
```

Latest checkpoints:
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/wt_lewm_v2_4_query_dynamics_vit_tiny_pusht_epoch_1_object.ckpt
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/wt_lewm_v2_4_query_dynamics_vit_tiny_pusht_weights.ckpt

Latest visualizations:
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_decoder_shortcut.png
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_feature_sanity.png
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_prediction.png
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_slot_identity.png
- /workspace/stable_worldmodel/wt-v24-query-dynamics-vit-tiny-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_teacher_forced_next.png

Next planned human/Codex action:
```text
Inspect v2.4 query-dynamics loss curves, next-prediction visualizations, target patch health, and shortcut metrics. The slot metric names are legacy labels and refer to query tokens in this run.
```

## 2026-05-05 04:27 UTC - v2.4 global-separated RoPE query decoder run

Reason:

```text
Epoch 2 teacher-forced visualization from the previous v2.4 anti-shortcut run
still showed poor next-patch reconstruction. Because teacher-forced decoding was
bad, the bottleneck looked like query representation + decoder binding rather
than predictor rollout. The previous run was interrupted at epoch 3 around
global_step=28800.
```

Code/config changes:

```text
- v2.4 qformer mode now supports disabling global/query fusion:
  cfg.wm.global_fuse_queries=False makes JointAdaptiveWTJEPA keep global as the
  adaptor/CLS global token, rather than pooling queries back into global.
- PatchQueryCrossAttentionDecoder now supports explicit 2D patch position
  conditioning and 2D RoPE in patch-to-query cross-attention.
- v2.4 config disables free per-patch learned decoder queries
  (decoder.learned_patch_queries=False) and uses shared patch query + position
  projection + RoPE.
- decoder_shortcut is now sparse during training:
  loss.decoder_shortcut.train_every_n_steps=100, while validation still logs
  pos-only/query-shuffle diagnostics.
- target patch SIGReg is kept unchanged.
```

Smoke:

```text
Passed py_compile for jepa.py, module.py, train.py.
Passed a 2-train-batch / 1-val-batch smoke with W&B disabled:
/root/.stable_worldmodel/wt-v24-sep-rope-smoke

Smoke produced 5 visualization panels under:
/root/.stable_worldmodel/wt-v24-sep-rope-smoke/visualizations

All tracked parameters received gradients on the first backward pass.
No nonfinite losses were reported in the smoke.
```

Formal run:

```text
tmux session:
wt_v24_sep_rope

watcher session:
wt_v24_sep_rope_watcher

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v24-query-dynamics-global-sep-rope-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v24-query-dynamics-global-sep-rope-pusht-wandb.log

run dir:
/workspace/stable_worldmodel/wt-v24-query-dynamics-global-sep-rope-pusht-wandb

watcher status:
/workspace/stable_worldmodel/wt-v24-query-dynamics-global-sep-rope-pusht-wandb/V24_SEP_ROPE_WATCHER_STATUS.md
```

Initial checks:

```text
W&B initially failed with entity=lewm permission denied; restarted with
wandb.config.entity=edward20121127.
Training entered epoch 1 successfully.
First observed gradient: global_step=0 grad_norm=3.31282 clipping=off.
First console train sample:
global_step=100 step_time=0.679s samples/s=188.6 loss=1.23031
structured=0.7164 sigreg=0.5139.
GPU snapshot after start: 28.2GB / 46.1GB, 100% util.
```

## 2026-05-05 04:55 UTC - v2.4 sep-rope query decoder with stronger SIGReg

Reason:

```text
The v2.4 query run still showed weak object-level next patch reconstruction.
Hypothesis from the discussion: global/query SIGReg might be too weak, while
dynamics patch-next losses should stay enabled.
```

Config changes:

```text
config/train/wt_lewm_v2_4.yaml
- output_model_name: wt_lewm_v2_4_query_dynamics_sep_rope_sigreg
- loss.sigreg.global_weight: 0.001 -> 0.0015
- loss.sigreg.slot_weight: 0.0001 -> 0.0005
- loss.sigreg.patch_target_weight kept at 0.00005
- dynamics patch losses kept enabled:
  patch_current.weight=0.3
  patch_tf_next.weight=0.3
  patch_next.weight=0.3
  delta_patch.weight=0.05
```

Smoke:

```text
Passed py_compile for jepa.py, module.py, train.py.
Passed 2 train batches + 1 val batch with W&B disabled.
Smoke first backward: grad_norm=5.54301 clipping=off.
No nonfinite losses were reported.
Smoke visualizations:
/workspace/stable_worldmodel/wt-v24-sep-rope-sigreg-smoke/visualizations
```

Formal run:

```text
tmux session:
wt_v24_sep_rope_sigreg

watcher session:
wt_v24_sep_rope_sigreg_watcher

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v24-query-dynamics-sep-rope-sigreg-pusht-wandb

local log:
/workspace/stable_worldmodel/wt-v24-query-dynamics-sep-rope-sigreg-pusht-wandb.log

run dir:
/workspace/stable_worldmodel/wt-v24-query-dynamics-sep-rope-sigreg-pusht-wandb

watcher status:
/workspace/stable_worldmodel/wt-v24-query-dynamics-sep-rope-sigreg-pusht-wandb/V24_SEP_ROPE_SIGREG_WATCHER_STATUS.md
```

Initial checks:

```text
Training started with W&B entity edward20121127.
Sanity validation at global_step=0 reported no nonfinite losses.
First observed gradient: global_step=0 grad_norm=4.05104 clipping=off.

First console train samples:
global_step=100 step_time=0.684s samples/s=187.2 loss=2.01147
structured=0.7746 sigreg=1.237 sigG=0.2275 sigS=0.8047 sigP=0.1118

global_step=200 step_time=0.680s samples/s=188.2 loss=1.65529
structured=0.5141 sigreg=1.141 sigG=0.2217 sigS=0.7109 sigP=0.1113

Observation: stronger SIGReg is now intentionally large and currently dominates
the total loss. Monitor whether object-level patch PCA improves; if dynamics
still does not improve, the next likely adjustment is reducing slot/query
SIGReg slightly rather than disabling patch-next dynamics.
```

## 2026-05-05 06:36 UTC - v2.4 query path simplification smoke

Reason:

```text
Stopped the running stronger-SIGReg v2.4 experiment to simplify the query model
before continuing experiments. The old qformer tokenizer path had become mostly
a compatibility wrapper and made the architecture look heavier than it was.
```

Changes:

```text
- Stopped tmux sessions:
  wt_v24_sep_rope_sigreg
  wt_v24_sep_rope_sigreg_watcher
- Added ConceptQueryStateBuilder for v2.4 query mode.
- v2.4 no longer uses QFormerQueryTokenizer.
- ConceptQueryStateBuilder requires adaptor query seeds and has no fallback
  learned query parameter.
- Predictor still receives adaptor.concept_tokens directly as query identity
  embedding.
- Set wm.qformer.refine_queries=False so the state builder is parameter-free
  in the main v2.4 config.
- Updated docs/wt_lewm_v2_4_implement.md to reflect the slimmer pipeline.
```

Smoke:

```text
Command:
2 train batches + 1 val batch, batch_size=4, W&B disabled.

Output dir:
/workspace/stable_worldmodel/wt-v24-slim-query-smoke2

Visualizations:
/workspace/stable_worldmodel/wt-v24-slim-query-smoke2/visualizations

Parameter count:
total=16,783,617
trainable=13,767,103

First backward:
All tracked parameters received gradients.

Train samples:
global_step=1 loss=1.09373 structured=1.041 sigreg=0.05069 grad_norm=5.44892
global_step=2 loss=1.09233 structured=1.041 sigreg=0.05118 grad_norm=5.33866

Nonfinite:
fit/nonfinite_any_loss_metric=0.0
validate/nonfinite_any_loss_metric=0.0
```

## 2026-05-05 08:35 UTC - v2.5 attributable predictive tokens implementation and smoke

Implemented WT-LeWM v2.5 from `docs/wt_lewm_v2_5_complete_plan.md`.

Architecture:

```text
RGB frames
-> trainable ViT-tiny encoder
-> PatchBasisTransformerAdaptor with EMA target adaptor
-> AttributablePredictiveTokenizer
   global attribution pooled token + 8 attributed spatial tokens
-> FactorizedSlotPredictor over [global, spatial tokens]
-> AttributionDecoder for predicted next EMA patch features
```

Main training losses:

```text
global_next + 0.1 * spatial_next
+ 0.2 * patch_next
+ SIGReg(global/spatial/patch target/recon) + patch_stat
+ weak attribution area/sharp regularization
```

Implementation notes:

```text
- Added PatchBasisTransformerAdaptor, AttributablePredictiveTokenizer, and
  AttributionDecoder in module.py.
- Added AttributableWTJEPA in jepa.py.
- Added v2.5 build branch and attributable_wtlejepa_v25_forward in train.py.
- Added config/train/wt_lewm_v2_5.yaml.
- Decoder shortcut is validation-only:
  loss.decoder_shortcut.train_every_n_steps=0.
- Current and teacher-forced decoder paths are skipped during training when
  their weights are 0, and kept for validation diagnostics/visualization.
- AttributionDecoder now decodes token-by-token and does not materialize
  (B,T,K,N,D) contribution tensors unless explicitly requested.
- Removed unused cls residual parameters when attribution.lambda_cls=0.
```

Smoke tests:

```text
py_compile:
.venv/bin/python -m py_compile module.py jepa.py train.py

Small smoke:
batch_size=4, 2 train batches, 1 validation batch, W&B disabled.
Output dir:
/workspace/stable_worldmodel/wt-v25-attributable-smoke-oomfix
Visualizations:
/workspace/stable_worldmodel/wt-v25-attributable-smoke-oomfix/visualizations

Small smoke train samples:
global_step=1 loss=0.881432 structured=0.2425 sigreg=0.6369 grad_norm=2.66073
global_step=2 loss=0.865764 structured=0.2425 sigreg=0.6212 grad_norm=2.47605
Nonfinite validation metrics were 0.

Batch-128 memory/loss smoke:
batch_size=128, 2 train batches, validation disabled, W&B disabled.
Output dir:
/workspace/stable_worldmodel/wt-v25-attributable-smoke-b128-scaled

Train samples after batch-size-aware SIGReg scaling:
global_step=1 loss=0.482272 structured=0.2559 sigreg=0.2243 grad_norm=2.17833
global_step=2 loss=0.486911 structured=0.2556 sigreg=0.2292 grad_norm=2.09096
Reserved GPU memory after run: ~27.9 GB on L40S. No OOM.
```

Conclusion:

```text
The first formal v2.5 launch hit OOM because train-time decoder shortcut ran
three extra full AttributionDecoder passes at batch_size=128. The fix was to
make shortcut validation-only and make the decoder memory-linear in tokens.

The batch-128 smoke also showed the document default SIGReg weights made SIGReg
dominate the loss (~20 vs structured ~0.24). Config weights were scaled for
batch_size=128, yielding a healthier startup ratio: structured ~0.256,
SIGReg ~0.224.
```

## 2026-05-05 08:40 UTC - v2.5 high-throughput config

Reason:

```text
User required batch_size=128 training step time <= 0.3s. The first v2.5
formal run had stable train step_time=0.630s at global_step=100, so it was
stopped and the implementation/config was tightened for throughput.
```

Efficiency changes:

```text
- patch_size: 14 -> 28, reducing patch grid from 16x16=256 to 8x8=64.
- PatchBasisTransformerAdaptor depth: 4 -> 1.
- AttributionDecoder hidden_dim: 512 -> 256.
- Predictor depth: 4 -> 2.
- Predictor mlp_dim: 1024 -> 512.
- SIGReg patch_num_patches: 16 -> 8.
- SIGReg num_proj: 512 -> 128.
```

Speed smoke:

```text
Command:
batch_size=128, 12 train batches, validation disabled, W&B disabled.

Output dir:
/workspace/stable_worldmodel/wt-v25-speed-test-p28

Steady train step times:
global_step=2  step_time=0.171s
global_step=3  step_time=0.170s
global_step=4  step_time=0.170s
global_step=5  step_time=0.170s
global_step=6  step_time=0.178s
global_step=7  step_time=0.209s
global_step=8  step_time=0.174s
global_step=9  step_time=0.172s
global_step=10 step_time=0.170s
global_step=11 step_time=0.171s

Warmup/epoch-end steps were slower and are not representative:
global_step=1 step_time=0.768s
global_step=12 step_time=0.542s

Reserved GPU memory at checkpoint: ~7.18 GB.
```

Visualization smoke:

```text
batch_size=4, 2 train batches, 1 validation batch, W&B disabled.
Output dir:
/workspace/stable_worldmodel/wt-v25-fast-smoke
Visualizations:
/workspace/stable_worldmodel/wt-v25-fast-smoke/visualizations

Validation visualization produced 5 panels successfully.
```

Formal fast run:

```text
tmux:
wt_v25_fast

local log:
/workspace/stable_worldmodel/wt-v25-attributable-fast-pusht-wandb.log

watcher:
/workspace/stable_worldmodel/wt-v25-attributable-fast-pusht-wandb/V25_FAST_WATCHER_STATUS.md

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-attributable-fast-pusht-wandb

Initial checks:
sanity validation nonfinite_any_loss_metric=0.0
global_step=0 grad_norm=1.61812 clipping=off
global_step=100 step_time=0.174s samples/s=736.0 loss=0.422369
global_step=200 step_time=0.178s samples/s=717.1 loss=0.373899
GPU memory during run: ~7.4 GB.
```

### 2026-05-05 WT-LeWM v2.5 16x16 patch-grid correction

The 8x8 `patch_size=28` fast run above was stopped because the patch grid is
too coarse for PushT contact/object detail. Final v2.5 keeps the 16x16 patch
grid (`img_size=224`, `patch_size=14`) and reaches the speed target by reducing
non-spatial capacity instead.

Final throughput-oriented config:

```text
patch grid: 16x16, patch_size=14
batch_size: 128
encoder: ViT-tiny hidden size 192, num_hidden_layers=7
PatchBasisTransformerAdaptor depth: 0
AttributionDecoder hidden_dim: 192
Predictor depth: 1
Predictor mlp_dim: 384
SIGReg num_proj: 64
metric/diagnostic logging throttled during training
patch_recon SIGReg: validation metric only
```

16x16 speed smoke:

```text
Command:
batch_size=128, 30 train batches, validation disabled, W&B disabled.

Output dir:
/workspace/stable_worldmodel/wt-v25-speed-test-p14-vit7

Steady train step times:
global_step=10 step_time=0.290s samples/s=441.9
global_step=20 step_time=0.291s samples/s=439.8
global_step=30 step_time=0.291s samples/s=440.5

Reserved GPU memory at checkpoint: ~14.45 GB.
```

Validation smoke:

```text
Output dir:
/workspace/stable_worldmodel/wt-v25-val-smoke-p14-vit7

Visualizations:
/workspace/stable_worldmodel/wt-v25-val-smoke-p14-vit7/visualizations

Result:
2 train batches + 1 validation batch completed successfully.
Validation visualization produced 5 panels successfully.
```

Formal 16x16 run:

```text
tmux:
wt_v25_train

local log:
/workspace/stable_worldmodel/wt-v25-attributable-p14-vit7-pusht-wandb.log

run dir:
/workspace/stable_worldmodel/wt-v25-attributable-p14-vit7-pusht-wandb

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-attributable-p14-vit7-pusht-wandb

Initial checks:
sanity validation nonfinite_any_loss_metric=0.0
global_step=0 grad_norm=2.55202 clipping=off
global_step=100 step_time=0.300s samples/s=427.3 loss=0.434585
global_step=200 step_time=0.292s samples/s=438.7 loss=0.433957
GPU memory during run: ~15.8 GB.
```

### 2026-05-05 WT-LeWM v2.5 anchored attributable-token collapse fix

Implemented the first repair pass from
`docs/wt_lewm_v2_5_attributable_tokens_collapse_fix_plan.md`.

Code/config changes:

```text
ViT-tiny restored to 12 layers.
AttributablePredictiveTokenizer now uses:
- fixed 2x4 spatial anchors for K=8
- scheduled anchor lambda, 2.0 -> 0.25 over 20000 steps
- learnable attribution logit scale, init 5.0
- separate global attribution scale warmup, 0.1 -> 1.0
- token id residual before final LN
- light position seed in the spatial value path

Training loss now includes:
- attr_sharp_loss
- attr_overlap_loss
- attr_area_loss
- attr_proto_loss
- attr_token_decorr_loss

New diagnostics include:
- assignment_pmax_mean/p90
- slot_area min/max/std
- slot_overlap mean/max
- prototype cosine
- anchor lambda/sigma/center distance
- spatial_content_token_cosine
```

Smoke tests:

```text
Static check:
python -m py_compile module.py jepa.py train.py

2 train batches + 1 validation batch, W&B disabled:
/workspace/stable_worldmodel/wt-v25-anchor-fix-smoke5

Result:
forward/backward passed, nonfinite_any_loss_metric=0.0
validation visualization saved 10 panels including sanity and epoch panels.
ViT config confirmed: hidden_size=192, num_hidden_layers=12, patch_size=14

Initial tokenizer diagnostics:
assignment_pmax_mean_metric ~= 0.64
assignment_entropy_metric ~= 0.85
slot_area_min/max ~= 0.09/0.16
spatial_token_cosine_offdiag_mean_metric ~= 0.992
spatial_content_token_cosine_offdiag_mean_metric = 1.0

Conclusion:
anchor assignment is no longer uniform at initialization, but content tokens
are still collapsed before real training. This is the planned Phase-A watch
item; if content-token cosine does not fall after early training, stop and
strengthen the tokenizer/value path instead of continuing to planning.
```

Formal run started:

```text
tmux:
wt_v25_fix_train

local log:
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb.log

run dir:
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-anchored-p14-vit12-pusht-wandb

Initial checks:
sanity validation nonfinite_any_loss_metric=0.0
global_step=0 grad_norm=69.2913 clipping=off
global_step=100 step_time=0.410s samples/s=312.3 loss=11.6347 structured=0.3273 sigreg=11.26
GPU memory at training start: ~20.4 GB.
```

Epoch 1 follow-up:

```text
Report:
docs/wt_lewm_v2_5_epoch1_report.md

Result:
Stopped after epoch 1 validation and one epoch-2 logging point.

Main conclusion:
The anchored tokenizer fixed the original uniform-token collapse, but the run
developed token usage collapse. Validation slot_area_min ~= 0.001 and
slot_area_max ~= 0.479, so at least one token is nearly dead and one token
dominates too much spatial area.

Decision:
Do not resume this run. Adjust area/anchor/sharpness schedule before restarting.
```

## 2026-05-05 WT-LeWM v2.5 balanced attributable tokenizer restart

Implemented `docs/wt_lewm_v2_5_no_stage_balanced_attributable_tokens_plan.md`.

Code/config changes:

```text
- AttributablePredictiveTokenizer now has per-token attribution bias.
- Attribution scale is capped by a smooth schedule, init 2.5 -> max 4.0.
- Anchor lambda now decays slowly, 2.0 -> 0.75 over 50000 steps.
- Spatial token pooling is area-normalized mean pooling with explicit [value, log(area), fixed token-id].
- Global token is lightly fused with the mean spatial token after tokenization.
- attr_sharp_loss is metric/compat only; attr_entropy_band_loss is the active entropy constraint.
- Added area/effective-token/dead-token/dominant-token/variance-ratio/norm-area-corr diagnostics.
- spatial_next.weight increased to 0.3; SIGReg global/spatial weights set to 0.09/0.01.
```

Smoke test:

```text
Static check:
python -m py_compile module.py train.py jepa.py

2 train batches + 1 validation batch, W&B disabled:
/workspace/stable_worldmodel/wt-v25-balanced-smoke

Validation visualizations:
/workspace/stable_worldmodel/wt-v25-balanced-smoke/visualizations

Result:
forward/backward passed and five validation panels were saved.
sanity slot_area_min ~= 0.113, slot_area_max ~= 0.137, effective_token_count ~= 7.98.
```

Formal run started:

```text
tmux:
wt_v25_balanced

local log:
/workspace/stable_worldmodel/wt-v25-balanced-p14-vit12-pusht-wandb.log

run dir:
/workspace/stable_worldmodel/wt-v25-balanced-p14-vit12-pusht-wandb

W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-balanced-p14-vit12-pusht-wandb

Initial checks:
sanity validation nonfinite_any_loss_metric=0.0
sanity effective_token_count ~= 7.98
sanity slot_area_min/max ~= 0.103/0.140
global_step=0 grad_norm=127.694 clipping=off
global_step=100 step_time=0.408s samples/s=313.6 loss=25.8081 structured=0.2685 sigreg=25.51
```

## 2026-05-05 WT-LeWM v2.5 token-only SIGReg + decoder lr restart

Change from previous v2.5 balanced run:

```text
- Disabled patch feature SIGReg in training:
  sigreg.patch_target_weight = 0.0
  sigreg.patch_recon_weight = 0.0
  sigreg.patch_stat_weight = 0.0
- Kept SIGReg only on global token and spatial/slot tokens.
- Split decoder optimizer group and set attribution decoder lr = 1e-4.
```

Smoke tests:

```text
python -m py_compile train.py module.py jepa.py

2 train batches + 1 validation batch, W&B disabled:
/workspace/stable_worldmodel/wt-v25-token-sigreg-smoke
/workspace/stable_worldmodel/wt-v25-token-sigreg-decoderlr-smoke

Result:
forward/backward passed. Optimizer split confirmed:
decoder_opt -> model.attribution_decoder, lr=1e-4
model_opt -> rest of model, base lr from config
```

Formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-token-sigreg-decoderlr-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v25-token-sigreg-decoderlr-p14-vit12-pusht-wandb.log

Checkpoint:
/workspace/stable_worldmodel/wt-v25-token-sigreg-decoderlr-p14-vit12-pusht-wandb/wt_lewm_v2_5_token_sigreg_decoderlr_p14_vit12_pusht_epoch_1_object.ckpt

Validation visualizations:
/workspace/stable_worldmodel/wt-v25-token-sigreg-decoderlr-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_slot_identity.png
/workspace/stable_worldmodel/wt-v25-token-sigreg-decoderlr-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_prediction.png
```

Epoch 1 result:

```text
Epoch 1 completed at global_step=27866.
Training was stopped shortly after epoch 2 started because validation confirmed token usage collapse.

Numerics:
nonfinite_any_loss_metric = 0
train step_time ~= 0.42 s
validate step_time ~= 0.323 s
sigP = 0 throughout train logs, confirming patch SIGReg was disabled.

Validation:
slot_area_min = 0.00108
slot_area_max = 0.31582
spatial_dead_token_rate = 0.49943
spatial_pmax_mean = 0.83205
spatial_entropy_mean = 0.44597
spatial_token_cosine_offdiag_mean = 0.15108
spatial_content_token_cosine_offdiag_mean = 0.38490
spatial_next_loss = 0.25364
token_next_loss = 0.54201
structured_pred_loss = 0.60006
```

Conclusion:

```text
Disabling patch feature SIGReg and raising decoder lr improved neither token coverage nor decoder attribution.
The failure mode is not all-token cosine collapse and not NaN/OOM; it is token usage collapse.
About half of the tokens are effectively dead, while decoder argmax is dominated by one token.
Patch feature SIGReg is therefore not the primary cause of v2.5 token usage collapse.

Next adjustment should target the attribution/tokenizer objective directly:
batch occupancy or target-area regularization, stronger empty-token penalty,
and/or decoder-mask/token-usage consistency so the decoder cannot ignore most tokens.
```

## 2026-05-06 v2.5.1 Shared Responsibility

Implemented v2.5.1 to make tokenizer assignment, token pooling, decoder mask, and patch loss share one responsibility map.

Design/code:

```text
Architecture doc:
docs/wt_lewm_v2_5_1_shared_responsibility_implement.md

Config:
config/train/wt_lewm_v2_5_1.yaml

Core changes:
module.py AttributionDecoder now accepts assignment and can use mask_source=assignment.
jepa.py AttributableWTJEPA passes tokenizer assignment into current decoding.
train.py v2.5 forward passes next-frame assignment into predicted/teacher-forced next decoding.
train.py patch loss can use per-token normalized responsibility loss.
```

Smoke test:

```text
python -m py_compile module.py jepa.py train.py

2 train batches + 1 validation batch, W&B disabled:
/workspace/stable_worldmodel/wt-v251-smoke

Result:
forward/backward/validation visualization passed.
Visualization files were saved under:
/workspace/stable_worldmodel/wt-v251-smoke/visualizations/
```

Formal run started:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v251-sharedresp-p14-vit12-pusht-wandb

tmux:
wt_v251_train
wt_v251_watch

Local log:
/workspace/stable_worldmodel/wt-v251-sharedresp-p14-vit12-pusht-wandb.log

Watcher status:
/workspace/stable_worldmodel/wt-v251-sharedresp-p14-vit12-pusht-wandb/V251_WATCHER_STATUS.md
```

Initial check:

```text
Training entered epoch 1.
At global_step=100, console loss=21.5125, structured=0.6101, sigreg=20.88.
nonfinite issues were not reported.
The decoder mask head is intentionally unused when mask_source=assignment; reconstruction uses tokenizer assignment.
```

### Follow-up: no-global patch recon + local RGB/edge anchor

The shared-responsibility run was stopped after epoch 1 because validation showed representation-level collapse:

```text
validate/sig_global_loss ~= 57.09
validate/sig_spatial_loss ~= 70.93
validate/target_global_variance_metric ~= 8.8e-08
validate/patch_next_loss_epoch ~= 0.00936
```

Interpretation:

```text
The low patch losses were not trustworthy; the patch/global feature space had become too easy/smooth.
SIGReg was acting as a collapse alarm rather than just a large weighted term.
```

Code/config changes:

```text
1. Paused old run:
   wt-v251-sharedresp-p14-vit12-pusht-wandb

2. Disabled global participation in patch reconstruction:
   config/train/wt_lewm_v2_5_1.yaml
   wm.decoder.global_bias_scale = 0.0
   wm.decoder.use_global_context = false

3. Added local RGB/edge patch anchor:
   train.py _local_patch_descriptor
   model.patch_local_head predicts a 20-dim descriptor per patch:
   2x2 RGB cell means + RGB mean/std + Sobel edge mean/max

4. Added training loss:
   loss.patch_local.weight = 1.0
```

Smoke:

```text
python -m py_compile module.py jepa.py train.py

2 train batches + 1 validation batch passed:
/workspace/stable_worldmodel/wt-v251-local-smoke
```

New formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v251-localrgb-noglobal-p14-vit12-pusht-wandb

tmux:
wt_v251_local_train
wt_v251_local_watch

Local log:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-p14-vit12-pusht-wandb.log

Watcher status:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-p14-vit12-pusht-wandb/V251_LOCAL_WATCHER_STATUS.md
```

Initial console check:

```text
global_step=100
loss=23.8693
structured=0.5838
sigreg=21.75
local=1.508
step_time=0.518s
```

The batch-128 local RGB/edge run later OOMed around early epoch 1. It was restarted as a clean batch-112 run with CUDA expandable segments:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v251-localrgb-noglobal-bs112-p14-vit12-pusht-wandb

tmux:
wt_v251_local_train
wt_v251_local_watch

Local log:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-bs112-p14-vit12-pusht-wandb.log

Watcher:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-bs112-p14-vit12-pusht-wandb/V251_LOCAL_WATCHER_STATUS.md

Initial status at global_step=300:
loss=19.2567
structured=0.5167
sigreg=17.25
patch_next=0.8825
effective_token_count=7.8645
dead_token_rate=0
nonfinite=0
step_time ~= 0.467s
```

## 2026-05-06 v2.5.1 batch-128 OOM diagnosis and fix

The lower-batch restarts were invalid under the current constraint and were stopped. Batch size must remain 128.

Observed OOMs:

```text
batch_size=128 localrgb/noglobal:
OOM around global_step ~= 300.
PyTorch allocated ~= 42.40 GiB, process memory ~= 44.29 GiB.

batch_size=128 compact-return retry:
OOM around global_step ~= 500.
PyTorch allocated ~= 42.59 GiB, process memory ~= 44.34 GiB.
```

Diagnosis:

```text
The configured batch size was not the root cause.
v2.5.1's training graph was too large at batch=128:
ViT-tiny-12 over 4 frames + current decoder + teacher-forced next decoder
+ predicted next decoder + local RGB/edge head + token/SIGReg objectives.

Returning the full training output dict also worsened memory pressure,
because it contained large feature/mask tensors. Compacting the fit output
helped but did not fully solve the peak-memory OOM.
```

Fixes applied:

```text
1. Fit stage now returns only compact scalar outputs:
   loss, console scalar losses, and nonfinite monitor scalars.

2. Enabled encoder activation checkpointing:
   encoder.gradient_checkpointing_enable()

3. Enabled AttributionDecoder activation checkpointing for per-token contrib_head.

4. Froze decoder mask_head when decoder.mask_source=assignment, because the learned
   mask head is unused in shared-responsibility mode.
```

Verification at unchanged batch_size=128:

```text
Probe:
/workspace/stable_worldmodel/oom_probe_bs128_ckpt_return

Command used limit_train_batches=320 and kept loader.batch_size=128.

Result:
global_step=640 completed without OOM.
step_time ~= 0.57-0.60s.
checkpoint memory log: allocated ~= 0.11 GiB, reserved ~= 8.12 GiB at epoch end.
```

New formal batch-128 run started after the memory fix:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v251-localrgb-noglobal-bs128-ckpt-p14-vit12-pusht-wandb

tmux:
wt_v251_local_train
wt_v251_local_watch

Local log:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-bs128-ckpt-p14-vit12-pusht-wandb.log

Watcher status:
/workspace/stable_worldmodel/wt-v251-localrgb-noglobal-bs128-ckpt-p14-vit12-pusht-wandb/V251_LOCAL_WATCHER_STATUS.md

Initial status:
global_step=300
step_time ~= 0.57s
GPU memory ~= 8.3 GiB
nonfinite_any_loss_metric not triggered
```

## 2026-05-06 v2.5.1 structural memory fix without checkpointing

The checkpoint-based run was stopped because it hid the model-graph issue instead
of fixing it.

Structural changes:

```text
1. Fit-time dense decoder now trains only predicted next reconstruction.
2. patch_current and patch_tf_next are validation/visualization diagnostics only.
3. patch_next uses the same tokenizer assignment for decoder mask and per-token
   responsibility loss.
4. In fit, target next assignment is stop-gradient before being used by the
   predicted-next decoder/loss.
5. Global token remains predicted and SIGReg-regularized, but does not participate
   in patch reconstruction.
6. Batch size remains 128.
7. encoder_gradient_checkpointing=false and decoder.use_checkpoint=false.
```

Verification:

```text
No-checkpoint batch-128 probe:
limit_train_batches=360
global_step=720 passed
step_time ~= 0.405-0.413s
reserved GPU memory ~= 17.37 GiB

Stop-gradient assignment smoke:
limit_train_batches=20
global_step=40 passed
step_time ~= 0.401-0.402s
reserved GPU memory ~= 17.05 GiB
```

Documentation updated:

```text
docs/wt_lewm_v2_5_1_shared_responsibility_implement.md
```

## 2026-05-06 v2.5.1 next-only stop-gradient epoch 1 monitor

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v251-nextonly-stopgrad-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v251-nextonly-stopgrad-bs128-p14-vit12-pusht-wandb.log

Checkpoint:
/workspace/stable_worldmodel/wt-v251-nextonly-stopgrad-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_1_shared_resp_nextonly_p14_vit12_pusht_epoch_1_object.ckpt
```

Epoch 1 completed validation at `global_step=27866`. The run was stopped after
checkpointing, before allowing epoch 2 to continue.

SIGReg scope in this run:

```text
global_weight = 0.09
spatial_weight = 0.01
patch_target_weight = 0.0
patch_recon_weight = 0.0
patch_stat_weight = 0.0
joint_weight = 0.0
```

So SIGReg backpropagates only through the global token and spatial/token
representations. Patch targets are not SIGReg-regularized.

Validation summary:

```text
validate/loss_epoch = 5.8952
validate/sigreg_loss_epoch = 5.8538
validate/sigreg_loss_fraction_metric_epoch = 0.9930
validate/sig_global_weighted_loss_epoch = 5.1437
validate/sig_spatial_weighted_loss_epoch = 0.7100
validate/sig_patch_target_weighted_loss_epoch = 0.0
validate/patch_next_loss_epoch = 0.0571
validate/patch_local_loss_epoch = 0.0154
validate/nonfinite_any_loss_metric_epoch = 0.0
```

Token/feature health:

```text
validate/effective_token_count_metric_epoch = 6.7191
validate/dead_token_rate_metric_epoch = 0.1250
validate/dominant_token_rate_metric_epoch = 0.0
validate/slot_area_min_metric_epoch = 0.00342
validate/slot_area_max_metric_epoch = 0.24336
validate/assignment_pmax_mean_metric_epoch = 0.64475
validate/assignment_entropy_metric_epoch = 0.87262
validate/spatial_content_token_cosine_offdiag_mean_metric_epoch = 0.82422
validate/spatial_token_cosine_offdiag_mean_metric_epoch = -0.13574
validate/target_global_variance_metric_epoch = 4.30e-07
validate/target_spatial_variance_metric_epoch = 0.79312
validate/target_patch_variance_per_dim_mean_metric_epoch = 0.00384
```

Interpretation:

```text
1. Batch size 128 is viable after the structural memory fix.
2. The shared-responsibility tokenizer did not collapse to only one or two live
   tokens, but one token is effectively weak/dead.
3. The global token collapsed very strongly: target_global_variance is about
   4e-7, and global SIGReg dominates almost the entire loss.
4. The validation visualizations show target/EMA patch PCA still preserves object
   structure, while predicted and teacher-forced reconstructions look like smooth
   spatial templates. This points to a token-to-decoder/predictor usage failure,
   not a patch target SIGReg failure.
```

Decision:

```text
Do not continue this exact run. The next simple change should remove the global
token from the training objective/state, or make it diagnostic only, so the model
is forced to carry predictive information through attributable spatial tokens.
```

## 2026-05-06 v2.5.2 no-global local-anchor epoch 1 monitor

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v252-no-global-local-anchor-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v252-no-global-local-anchor-bs128-p14-vit12-pusht-wandb.log

Checkpoint:
/workspace/stable_worldmodel/wt-v252-no-global-local-anchor-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_2_no_global_local_anchor_p14_vit12_pusht_epoch_1_object.ckpt

Implementation note:
docs/wt_lewm_v2_5_2_no_global_local_anchor_implement.md
```

Epoch 1 completed validation at `global_step=27866`. The run was stopped after
the epoch 1 checkpoint was saved and before continuing epoch 2.

Main v2.5.2 changes:

```text
1. Global token is removed from prediction, patch reconstruction, and SIGReg
   backpropagation.
2. The predictor operates only on attributable spatial tokens.
3. Decoder uses shared responsibility from the tokenizer assignment; global
   context is disabled.
4. Patch SIGReg stays off. SIGReg trains only spatial/token representations.
```

Validation summary:

```text
validate/loss_epoch = 0.40155
validate/structured_pred_loss_epoch = 0.05577
validate/patch_next_loss_epoch = 0.21138
validate/patch_local_loss_epoch = 0.00883
validate/sigreg_loss_epoch = 0.29231
validate/nonfinite_any_loss_metric_epoch = 0.0
validate/skip_optimizer_step_metric_epoch = 0.0
```

Token and assignment health:

```text
validate/effective_token_count_metric_epoch = 4.66658
validate/dead_token_rate_metric_epoch = 0.00764
validate/dominant_token_rate_metric_epoch = 0.0
validate/slot_area_min_metric_epoch = 0.00975
validate/slot_area_max_metric_epoch = 0.45209
validate/slot_area_std_metric_epoch = 0.13690
validate/spatial_pmax_mean_metric_epoch = 0.78243
validate/spatial_entropy_mean_metric_epoch = 0.61113
validate/spatial_token_cosine_offdiag_mean_metric_epoch = -0.12061
validate/spatial_content_token_cosine_offdiag_mean_metric_epoch = 0.63200
```

Feature and prediction health:

```text
validate/target_spatial_variance_metric_epoch = 0.84493
validate/target_patch_variance_per_dim_mean_metric_epoch = 0.09119
validate/pred_spatial_variance_ratio_metric_epoch = 0.99283
validate/pred_next_patch_recon_variance_per_dim_mean_metric_epoch = 0.08196
validate/patch_next_patch_err_mse_metric_epoch = 0.34323
```

Decoder shortcut validation:

```text
validate/decoder_shortcut_zero_margin_metric_epoch = 1.32310
validate/decoder_shortcut_pos_margin_metric_epoch = 1.32310
validate/decoder_shortcut_shuffle_margin_metric_epoch = 0.00579
```

Interpretation:

```text
1. v2.5.2 fixed the v2.5.1 global-token failure. Global SIGReg is no longer
   dominating because global is not trained in this variant.
2. There is no numerical failure: no NaN, no skipped optimizer steps, and no
   two-token collapse.
3. The tokenizer still has a usage imbalance: effective token count is about
   4.7 out of 8, slot_area_max is slightly above 0.45, and slot_area_min is below
   0.01. The watcher correctly marked this as critical.
4. Visual inspection shows assignment/decoder masks are now shared and aligned,
   but the learned tokens mostly partition the image into anchor-like spatial
   regions rather than object-centric concepts.
5. The decoder remains too insensitive to token content: the slot-shuffle margin
   is only 0.0058, and the shuffle visualization is nearly identical to normal
   reconstruction. So shared responsibility fixed mask choice, but not content
   attribution.
```

Decision:

```text
Do not continue this exact run. The next improvement should keep the no-global
setup, but make reconstruction depend on token content rather than only on
assignment/position. The simplest next direction is to add a lightweight
content-dependent per-token basis or residual head and give the decoder a
nonzero shuffle penalty, while also strengthening occupancy balance enough to
keep effective tokens above about 5.5.
```

## 2026-05-06 v2.5.3 content-bound decoder started

Implementation:

```text
Config:
config/train/wt_lewm_v2_5_3.yaml

Architecture note:
docs/wt_lewm_v2_5_3_content_decoder_implement.md
```

Code change:

```text
module.py AttributionDecoder now adds a lightweight per-token content residual:
proposal_{k,i} = contrib_head(S_k + pos_i) + alpha * content_residual_head(S_k)

content_residual_head = LayerNorm(D) -> Linear(D, D)
alpha init = 0.5, trainable
```

Training constraint:

```yaml
loss.decoder_shortcut:
  weight: 0.5
  margin: 0.05
  train_every_n_steps: 20
  eval: True
```

The effective-token target is intentionally unchanged from v2.5.2. We accept
about 4-5 effective tokens for now and focus on forcing decoder content usage.

Smoke test:

```text
batch_size = 128
limit_train_batches = 2
status = passed
all tracked parameters received gradients on first backward
reserved GPU memory after smoke checkpoint ~= 27.24 GB
```

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v253-content-decoder-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v253-content-decoder-bs128-p14-vit12-pusht-wandb.log

tmux:
wt_v253_train
```

Early training check:

```text
global_step=100  step_time=0.394s  loss=13.9351 structured=0.2826 sigreg=6.031 local=7.594
global_step=300  step_time=0.406s  loss=12.2890 structured=0.2352 sigreg=5.281 local=6.745
global_step=600  step_time=0.395s  loss=10.1251 structured=0.1206 sigreg=5.281 local=4.696
GPU memory in formal run ~= 26.8 GB
nonfinite metrics at initial validation = 0
```

The run is active and numerically healthy at startup.

## 2026-05-06 v2.5.3 content-bound decoder stopped during epoch 1

Status:

```text
Stopped before epoch 1 validation.
Reason: watcher detected predicted spatial token variance collapse.
Train tmux session wt_v253_train stopped.
Watcher tmux session wt_v253_watch stopped.
```

Last watcher snapshot:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v253-content-decoder-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v253-content-decoder-bs128-p14-vit12-pusht-wandb.log

watcher step ~= 9.9k
console global_step ~= 10.4k
loss = 1.3829
structured = 0.8747
sigreg = 0.4453
patch_next = 1.2176
pred_spatial_variance_ratio = 0.0068
target_spatial_variance = 0.9216
target_patch_variance = 0.1590
nonfinite = 0
```

Tokenizer/assignment state was still acceptable:

```text
effective_tokens = 5.9250
dead_rate = 0.0000
dominant_rate = 0.0000
area_min = 0.0180
area_max = 0.3553
assignment_pmax_mean = 0.7509
assignment_entropy = 0.6839
spatial_token_cosine_offdiag_mean = -0.1221
spatial_content_token_cosine_offdiag_mean = 0.8477
```

Decoder shortcut/content-usage signal improved:

```text
decoder_shortcut_shuffle_margin = 0.0546
decoder_shortcut_zero_margin ~= 1515
decoder_shortcut_pos_margin ~= 1515
```

Interpretation:

```text
The content residual and nonzero shuffle constraint did make the decoder more
token-content-sensitive. The failure moved from "decoder ignores token content"
to "predicted spatial tokens lose variance and patch_next rises sharply".

This is not a NaN failure and not a token-count collapse. It is a dynamics /
predicted-token collapse. Continuing to epoch 1 validation would mostly waste
compute because the watcher already saw pred_spatial_variance_ratio far below
the 0.1 critical threshold.
```

Decision:

```text
Do not continue v2.5.3 as-is.

For the next attempt, keep the shared-responsibility decoder idea, but make the
decoder content-usage constraint less able to reshape the representation used by
the predictor. A clean next change is to compute the shuffle/content shortcut
with detached spatial tokens so the pressure trains the decoder to use content
without pulling the tokenizer/predictor state into a low-variance regime.

Also consider reducing shortcut weight/frequency or the initial content residual
scale if the detached variant is still unstable.
```

## 2026-05-06 v2.5.3 detached shortcut inputs implemented

Change:

```text
The decoder shortcut branch now supports:

loss.decoder_shortcut.detach_inputs: True

When enabled, the normal / zero-token / pos-only / shuffled-token decoder
passes used by decoder_shortcut_loss receive detached global tokens, detached
spatial tokens, and detached assignment masks.
```

Code:

```text
train.py: decoder_shortcut block in the v2.5 attributable loss
config/train/wt_lewm_v2_5_3.yaml
docs/wt_lewm_v2_5_3_content_decoder_implement.md
scripts/watch_v25_balanced_epoch1.py
```

Purpose:

```text
Keep the shuffle/content anti-shortcut signal, but make it mostly train the
attribution decoder. This avoids directly pulling the tokenizer, patch adaptor,
or predictor state through the shortcut objective, which was the likely cause
of the v2.5.3 predicted-spatial variance collapse.
```

Smoke test:

```text
Command:
wt_lewm_v2_5_3, batch_size=4, limit_train_batches=2,
loss.decoder_shortcut.train_every_n_steps=1

Status:
passed

Notes:
py_compile passed for train.py, module.py, jepa.py, scripts/watch_v25_balanced_epoch1.py.
The smoke run reached first backward; all tracked parameters received gradients.
Two training batches completed without runtime or nonfinite failure.
```

## 2026-05-06 v2.5.3 detached shortcut formal run started

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-wandb.log

Watcher status:
/workspace/stable_worldmodel/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-wandb/V253D_WATCHER_STATUS.md

tmux:
wt_v253d_train
wt_v253d_watch
```

Startup:

```text
first backward: all tracked parameters received gradients
GPU memory ~= 27.8 GB
global_step=100 step_time=0.405s loss=13.4244 structured=0.2558 sigreg=5.906 local=7.235
global_step=200 step_time=0.402s loss=12.4611 structured=0.2354 sigreg=5.406 local=6.792
```

Monitoring plan:

```text
Watch epoch 1 for nonfinite loss, token-count collapse, area collapse,
pred_spatial_variance_ratio collapse, patch_next blow-up, and whether detached
shortcut keeps shuffle/content pressure without destabilizing predicted tokens.
```

Interruption:

```text
The automated monitor stopped this run before epoch 1 completed when
pred_spatial_variance_ratio reached 0.0499 at watcher step ~= 9300.

User then requested not to stop automatically and to observe manually.
No mid-epoch checkpoint existed in the run directory, so the exact step could
not be resumed.
```

Restart for manual observation:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-observe-wandb

Local log:
/workspace/stable_worldmodel/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-observe-wandb.log

tmux:
wt_v253d_observe

Watcher:
none. Do not auto-stop this run.
```

## 2026-05-06 v2.5.3 rerun after manual-stop request

Stopped:

```text
tmux session stopped:
wt_v253d_observe
```

New run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-rerun-wandb

Local log:
/workspace/stable_worldmodel/wt-v253-detached-shortcut-bs128-p14-vit12-pusht-rerun-wandb.log

tmux:
wt_v253d_rerun

Watcher:
none. Do not auto-stop this run.
```

Startup note:

```text
first backward completed
all tracked parameters received gradients
initial grad_norm was high: 926.711
```

## 2026-05-06 v2.5.4 residual patch dynamics

Implemented v2.5.4 to avoid asking eight attributable tokens to regenerate the
entire dense patch feature map. The decoder now predicts a token-conditioned
residual on top of the current EMA patch basis:

```text
P_hat_{t+1} = P*_t + Delta(P*_t, A_{t+1}, S_hat_{t+1}, pos)
```

Files:

```text
module.py: PatchResidualAttributionDecoder
jepa.py: AttributableWTJEPA.decode_tokens(current_patches=...)
train.py: v2.5 branch passes current_for_delta into the residual decoder
config/train/wt_lewm_v2_5_4.yaml
docs/wt_lewm_v2_5_4_residual_patch_dynamics_implement.md
```

Smoke test passed:

```text
config: config/train/wt_lewm_v2_5_4.yaml
batch_size=4
limit_train_batches=2
limit_val_batches=1
validation panels saved to /workspace/stable_worldmodel/wt-v254-smoke/visualizations
```

Started formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb.log

tmux:
wt_v254_train

Watcher:
wt_v254_watch
/workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb/V254_WATCHER_STATUS.md
```

Early monitor:

```text
global_step ~= 1700
nonfinite_any_loss_metric = 0
step_time ~= 0.37-0.38s at batch_size=128
GPU memory ~= 17.7 GB
sigreg weighted loss fell from ~21 to ~2.6
pred_spatial_variance_ratio ~= 1.0
target_spatial_variance rose to ~0.9
effective_token_count ~= 6.7
slot_area_min ~= 0.012, warning but not a hard token-count collapse
spatial token cosine mean moved from ~0.99 to near 0
spatial content token cosine remains high (~0.99), still a risk to watch
```

## 2026-05-07 v2.5.4 stage 2 from epoch 6

Stopped the original v2.5.4 run after epoch 6 had been saved and the process
had entered epoch 7. The first six epochs are treated as stage 1.

Stage 2 starts from the epoch 6 model object checkpoint while intentionally
resetting optimizer and LR scheduler state:

```text
source checkpoint:
/workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_4_residual_patch_dynamics_p14_vit12_pusht_epoch_6_object.ckpt

config:
config/train/wt_lewm_v2_5_4_stage2.yaml

code support:
train.py wm.init_model_object_ckpt
```

Stage 2 loss weights:

```yaml
loss:
  sigreg:
    spatial_weight: 0.05
  patch_next:
    weight: 1.5
  spatial_next:
    weight: 0.25
```

Smoke test:

```text
strict load: all keys matched
2 train batches + 1 val batch completed
fresh optimizer/scheduler confirmed
```

Formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-stage2-e6-sig005-pnext15-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-stage2-e6-sig005-pnext15-wandb.log

tmux:
wt_v254_stage2
```

Startup signal:

```text
CALLING trainer.fit with ckpt_path=None
[init] loaded model object checkpoint: <All keys matched successfully>
[train] epoch=1/4 start global_step=0
global_step=100 lr=8.977e-06 step_time=0.380s loss=1.858 structured=0.160 sigreg=1.672
```

Follow-up: stopped the `spatial_weight=0.05` stage2 run before any epoch
checkpoint because the weighted SIGReg term dominated too strongly. Also tried
`spatial_weight=0.006` briefly, then stopped it before checkpointing.

Restarted stage2 from the same epoch 6 object checkpoint with:

```yaml
loss:
  sigreg:
    spatial_weight: 0.01
  patch_next:
    weight: 1.5
  spatial_next:
    weight: 0.25
```

Formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-stage2-e6-sig001-pnext15-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-stage2-e6-sig001-pnext15-wandb.log

tmux:
wt_v254_stage2
```

Startup signal:

```text
[init] loaded model object checkpoint: <All keys matched successfully>
CALLING trainer.fit with ckpt_path=None
validate/sig_spatial_loss = 55.0
validate/sig_spatial_weighted_loss = 0.5508
global_step=100 loss=0.5269 structured=0.1601 sigreg=0.3379 lr=8.977e-06
```

2026-05-07 follow-up: the `sig001` stage2 run with inherited optimizer
settings (`lr=5e-5`, `decoder_lr=1e-4`, logged lr around `9e-5`) did not
show useful early fine-tune descent. Rolling train-step windows through about
`global_step=20k` were effectively flat/noisy: `structured` moved from about
`0.173` early to `0.179-0.183` later, and there was one local-loss spike
(`local=0.333`, `grad_norm=38.5`). The run was stopped before epoch 1
validation.

Restarted from the same epoch 6 object checkpoint with lower LR and unchanged
`sigreg.spatial_weight=0.01`. `patch_local.weight` was reduced from `5.0` to
`1.0` to remove the observed local-loss spike source:

```yaml
optimizer:
  lr: 1.5e-5
  decoder_lr: 2e-5

loss:
  patch_local:
    weight: 1.0
  sigreg:
    spatial_weight: 0.01
  patch_next:
    weight: 1.5
  spatial_next:
    weight: 0.25
```

Two short LR probes were stopped before checkpointing:

```text
wt-v254-stage2-e6-low-lr-sig001-pnext15-wandb
  lr=2e-5, decoder_lr=3e-5
  early structured drifted up from ~0.16-0.17 toward ~0.18-0.19

wt-v254-stage2-e6-lr1e5-dec15e6-sig001-pnext15-wandb
  lr=1e-5, decoder_lr=1.5e-5
  more conservative, but no clear descent by ~global_step=3100
```

Current run kept for epoch 1 validation:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-stage2-e6-lr15e5-dec2e5-sig001-pnext15-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-stage2-e6-lr15e5-dec2e5-sig001-pnext15-wandb.log

tmux:
wt_v254_stage2_lr15e5
```

Early signal through about `global_step=4600`: training is numerically stable,
`patch_local` stays low (`~0.003-0.006`) and gradients stay modest, but
`structured` still does not show a real downward trend. Decision: stop
frequent LR restarts and let this middle-LR run reach full epoch 1 validation
before making the next decision.

2026-05-07 dynamics-stage2 restart: changed stage 2 into predictor/token
dynamics fine-tune from the stage 1 epoch 6 object checkpoint. The key fix is
that the spatial target coordinate system is now fixed instead of being
implicitly reset by the new trainer global step:

```yaml
wm:
  init_model_object_ckpt: /workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_4_residual_patch_dynamics_p14_vit12_pusht_epoch_6_object.ckpt
  freeze_dynamics_target: true
  freeze_modules:
    - encoder
    - adaptor
    - ema_adaptor
    - tokenizer
    - patch_local_head
  fixed_tokenizer_global_step: 50000
  patch_target:
    update: false

loss:
  spatial_next:
    weight: 1.0
  patch_next:
    weight: 0.5
  patch_local:
    weight: 0.0
  sigreg:
    spatial_weight: 0.01
```

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-stage2-dynft-e6-spatial1-pnext05-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-stage2-dynft-e6-spatial1-pnext05-wandb.log

tmux:
wt_v254_stage2_dynft
```

Startup check: checkpoint loaded with all keys matched; frozen modules left
`1.318M/7.526M` parameters trainable. Sanity validation before training:
`spatial_next_loss=0.142`, `spatial_next_cosine=0.922`,
`target_spatial_variance=0.911`, `spatial_dead_token_rate=0`,
`spatial_area_min=0.0127`, `spatial_area_max=0.437`. Early train speed after
freezing is about `0.11s/step` at batch size 128.

Epoch 1 validation completed at `global_step=13933`; training continued into
epoch 2. Result:

```text
validate/loss_epoch                 = 0.52845
validate/structured_pred_loss_epoch = 0.15770
validate/spatial_next_loss_epoch    = 0.11356
validate/spatial_next_cosine_epoch  = 0.93704
validate/patch_next_loss_epoch      = 0.08826
validate/pred_spatial_variance_ratio_epoch = 0.79574
validate/target_spatial_variance_epoch     = 0.91050
validate/effective_token_count_epoch = 4.827
validate/spatial_dead_token_rate_epoch = 0.0
validate/spatial_area_min_epoch = 0.0127
validate/spatial_area_max_epoch = 0.4363
validate/nonfinite_any_loss_epoch = 0.0
```

Comparison to pre-train sanity validation in the same run: `spatial_next_loss`
improved from `0.14205` to `0.11356`, `spatial_next_cosine` from `0.9219` to
`0.9370`, and `pred_spatial_variance_ratio` from `0.738` to `0.796`. Compared
with the earlier moving-target stage2 final (`spatial_next_loss ~= 0.218`,
`spatial_next_cosine ~= 0.876`, `pred_spatial_variance_ratio ~= 0.654`), this
is a clear improvement. Visuals show no token-collapse failure: assignments
and decoder masks remain aligned and all tokens remain active enough for
`effective_token_count ~= 4.8`. Prediction PCA closely matches target PCA, but
the predicted delta map is still broad/smooth, so dynamics is improved rather
than solved.

2026-05-07 v2.5.5 patch target health implementation: added a lightweight
target-patch anti-collapse constraint without re-enabling direct patch SIGReg.
The new objective keeps SIGReg on global/spatial tokens, while patch target
health acts on the online patch residual:

```yaml
loss:
  patch_target_health:
    enabled: true
    residual_sig_weight: 0.005
    spatial_var_weight: 0.05
    dim_var_weight: 0.05
    local_weight: 5.0
    spatial_std_floor: 0.25
    dim_std_floor: 0.05
    num_patches: 16
  sigreg:
    patch_target_weight: 0.0
    patch_recon_weight: 0.0
    patch_stat_weight: 0.0
```

Implementation notes:

```text
config: config/train/wt_lewm_v2_5_5.yaml
doc:    docs/wt_lewm_v2_5_5_patch_target_health_implement.md
code:   train.py::_patch_target_health_loss
```

Smoke test passed with batch size 8, two train batches and one validation
batch. It verified forward/backward, validation, compact metrics, checkpoint
save, and no non-finite loss. The formal run will monitor whether target patch
features remain non-constant while token usage and dynamics stay healthy.

Formal v2.5.5 run started:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb

tmux:
wt_v255_train

Local log:
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb.log
```

Epoch 1 completed at `global_step=27866` and the run continued into epoch 2.
Checkpoint and visualizations were saved:

```text
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_5_patch_target_health_p14_vit12_pusht_epoch_1_object.ckpt
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_prediction.png
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_teacher_forced_next.png
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_feature_sanity.png
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_slot_identity.png
```

Epoch 1 result:

```text
validate/loss_epoch = 0.66798
validate/structured_pred_loss_epoch = 0.31867
validate/patch_next_loss_epoch = 0.26208
validate/spatial_next_loss_epoch = 0.22639
validate/effective_token_count_metric_epoch = 6.773
validate/spatial_dead_token_rate_metric_epoch = 0.0221
validate/target_patch_near_constant_metric_epoch = 0.0
validate/target_patch_variance_per_dim_mean_metric_epoch = 1.0618
validate/target_patch_variance_per_dim_min_metric_epoch = 0.2773
validate/target_patch_cosine_offdiag_mean_metric_epoch = 0.0177
validate/nonfinite_any_loss_metric_epoch = 0.0
```

Interpretation: v2.5.5 did not reproduce the v2.5.3 target-patch collapse.
The pre-train sanity validation had `target_patch_variance_per_dim_mean=0.031`
and cosine offdiag `0.971`; after epoch 1 these moved to variance mean `1.062`
and cosine offdiag `0.018`, meaning the patch targets became diverse rather
than near-constant. Token usage is acceptable (`effective_token_count=6.77`,
dead token rate about `2.2%`). Training compact metrics also show the new
health loss falling from about `11.5` early to about `0.3-0.4` at the end of
epoch 1, while SIGReg fell from about `22` to `0.3-0.4`.

2026-05-08 v2.5.5 epoch 4 evaluation:

```text
visualization:
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_4_step_111464_batch_0_sample_0_teacher_forced_next.png
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_4_step_111464_batch_0_sample_0_prediction.png
/workspace/stable_worldmodel/wt-v255-patch-target-health-bs128-p14-vit12-pusht-wandb/visualizations/epoch_4_step_111464_batch_0_sample_0_slot_identity.png

validate/loss_epoch = 0.60814
validate/structured_pred_loss_epoch = 0.52082
validate/patch_next_loss_epoch = 0.42597
validate/spatial_next_loss_epoch = 0.37938
validate/effective_token_count_metric_epoch = 7.501
validate/spatial_dead_token_rate_metric_epoch = 0.0
validate/target_patch_near_constant_metric_epoch = 0.0
validate/target_patch_variance_per_dim_mean_metric_epoch = 1.1187
validate/target_patch_variance_per_dim_min_metric_epoch = 0.7751
validate/target_patch_cosine_offdiag_mean_metric_epoch = 0.0020
validate/nonfinite_any_loss_metric_epoch = 0.0
```

Conclusion: the current v2.5.5 model is not collapsed. Patch targets remain
high-variance and non-constant, and token usage is healthy. The teacher-forced
and predicted PCA panels are visually close to the target PCA, but the
remaining errors are concentrated around local object/contact regions. The
main weakness is now a dynamics plateau: `patch_next_loss` and
`spatial_next_loss` rose after epoch 1 and then only improved slightly from
epoch 2 to epoch 4. This points to predictor/dynamics capacity or weighting as
the next bottleneck, not target-feature collapse.

2026-05-08 v2.5.5 epoch 5 target PCA concern:

```text
validate/loss_epoch = 0.58172
validate/structured_pred_loss_epoch = 0.50607
validate/patch_next_loss_epoch = 0.41281
validate/spatial_next_loss_epoch = 0.37305
validate/effective_token_count_metric_epoch = 7.571
validate/spatial_dead_token_rate_metric_epoch = 0.0
validate/target_patch_near_constant_metric_epoch = 0.0
validate/target_patch_variance_per_dim_mean_metric_epoch = 1.1328
validate/target_patch_variance_per_dim_min_metric_epoch = 0.7953
validate/target_patch_cosine_offdiag_mean_metric_epoch = 0.0025
```

The epoch 5 target PCA is visually worse than the epoch 4 target PCA: it is
high-variance and non-collapsed, but more texture-like/noisy and less clearly
object-aligned. This suggests the patch target health objective solved the
anti-collapse problem but may now over-emphasize decorrelation/variance without
enough local semantic or spatial smoothness. The remaining dynamics plateau is
therefore partly a target-coordinate problem: the predictor is being asked to
forecast a healthy but visually noisy patch-feature basis.

2026-05-08 v2.5.6 edge-smooth patch target run: changed patch target health to
a bounded and edge-aware objective:

```yaml
loss:
  patch_target_health:
    residual_sig_weight: 0.001
    spatial_var_weight: 0.03
    dim_var_weight: 0.03
    local_weight: 5.0
    edge_smooth_weight: 0.02
    spatial_std_floor: 0.20
    spatial_std_ceil: 0.65
    dim_std_floor: 0.04
    dim_std_ceil: 1.25
    smooth_rgb_sigma: 0.15
    smooth_edge_strength: 1.0
```

Implementation:

```text
config: config/train/wt_lewm_v2_5_6.yaml
doc:    docs/wt_lewm_v2_5_6_edge_smooth_patch_target_implement.md
code:   train.py::_patch_target_health_loss
```

Smoke test passed with two train batches and one validation batch. Formal run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb

tmux:
wt_v256_train

Local log:
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb.log
```

Epoch 1 monitoring criteria: target patch should stay non-constant, but target
PCA should be less noisy than v2.5.5 epoch 5; token usage should remain healthy;
`patch_next_loss` and `spatial_next_loss` should not regress sharply.

v2.5.6 epoch 1 completed at `global_step=27866` and training continued into
epoch 2.

```text
checkpoint:
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_6_edge_smooth_patch_target_p14_vit12_pusht_epoch_1_object.ckpt

visualizations:
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_teacher_forced_next.png
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_prediction.png
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_feature_sanity.png
/workspace/stable_worldmodel/wt-v256-edge-smooth-patch-target-bs128-p14-vit12-pusht-wandb/visualizations/epoch_1_step_27866_batch_0_sample_0_slot_identity.png
```

Metrics:

```text
validate/loss_epoch = 0.93021
validate/structured_pred_loss_epoch = 0.34462
validate/patch_next_loss_epoch = 0.29272
validate/spatial_next_loss_epoch = 0.20759
validate/effective_token_count_metric_epoch = 5.869
validate/spatial_dead_token_rate_metric_epoch = 0.0
validate/target_patch_near_constant_metric_epoch = 0.0
validate/target_patch_variance_per_dim_mean_metric_epoch = 0.9254
validate/target_patch_variance_per_dim_min_metric_epoch = 0.1028
validate/target_patch_cosine_offdiag_mean_metric_epoch = 0.1116
validate/nonfinite_any_loss_metric_epoch = 0.0
```

Comparison to v2.5.5 epoch 1:

```text
v2.5.5: patch_next=0.262, spatial_next=0.226, effective_tokens=6.77,
        target_var_mean=1.062, target_var_min=0.277, target_cos=0.018

v2.5.6: patch_next=0.293, spatial_next=0.208, effective_tokens=5.87,
        target_var_mean=0.925, target_var_min=0.103, target_cos=0.112
```

Interpretation: v2.5.6 does what it was designed to test. The target PCA is
visually much smoother and less checkerboard/noisy than v2.5.5 epoch 5. It is
not collapsed (`near_constant=0`, variance mean `0.925`), but the target basis
is less fully decorrelated and token usage is lower than v2.5.5. This looks
like a better target-coordinate system for planning/dynamics, but it may be
slightly too conservative on diversity. Continue observing later epochs before
changing anything.
