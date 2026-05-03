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
