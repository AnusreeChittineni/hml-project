# Running on PACE

Works on ICE and Phoenix. `<gtid>` is your GT username. Connect to the GT VPN first.

## 1. Get the code onto scratch

The repo, environment, caches and results all live in one folder, so put it on scratch (home is small).

**Copy from your machine with scp** (Windows PowerShell, from the repo folder). Use the zip rather than
copying the folder: it leaves out `.venv`, `data/` and `results/`, which are Windows- or machine-specific
and are rebuilt on PACE.

```powershell
scp hml-project.zip <gtid>@login-ice.pace.gatech.edu:scratch/
ssh <gtid>@login-ice.pace.gatech.edu
```

Then on PACE:

```bash
cd ~/scratch
unzip -o hml-project.zip && cd hml-project
```

To send changes later, copy single files (`scp numsense/stimuli/build.py <gtid>@login-ice.pace.gatech.edu:scratch/hml-project/numsense/stimuli/`)
or send a new zip and run `unzip -o` again. Your `.venv`, `.cache` and `results` on PACE are kept.

**Or with git**, once the code is pushed:

```bash
ssh <gtid>@login-ice.pace.gatech.edu        # Phoenix: login-phoenix.pace.gatech.edu
cd ~/scratch
git clone <your repo URL> hml-project && cd hml-project
```

Run every command below from `~/scratch/hml-project` in that shell.

## 2. Set up once (login node)

Creates `.venv` and downloads the ResNet-50 weights and about 1,300 PixMo photos, so the jobs themselves
need no internet.

```bash
bash pace/setup.sh
```

If `module load anaconda3` fails, run `module spider anaconda3` and pass a version:
`export PACE_PYTHON_MODULE=anaconda3/<version>`. Photo links are Flickr URLs; some are dead and are
dropped. The table it prints shows how many are left per count.

## 3. Phoenix only: account and queue

```bash
pace-quota                                  # lists your charge accounts
export SBATCH_ACCOUNT=<account> SBATCH_QOS=embers
```

`embers` is the free queue and can be preempted; `inferno` is charged. On ICE skip this, unless `sbatch`
says an account, partition or QOS is missing (then set `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_QOS`).

## 4. Try one seed first

```bash
mkdir -p logs
sbatch --array=0 pace/core.sbatch
squeue -u $USER
tail -f logs/core_0_<jobid>.out             # ends with "[core] tables in results/core/seed0"
```

## 5. Run everything

```bash
bash pace/submit_all.sh
```

This submits three jobs. Seed 0 is already cached and finishes quickly.

| job | what | asks for |
|---|---|---|
| `numsense-core` | seeds 0-9 as an array (H1, H1b, H2) | 1 GPU, 8 CPUs, 3 h each |
| `numsense-photos` | photos and permutation test (H3) | 1 GPU, 8 CPUs, 6 h |
| `numsense-aggregate` | tests and figures, after both succeed | 2 CPUs, 20 min |

## 6. Get the results

On your own machine:

```powershell
scp -r <gtid>@login-ice.pace.gatech.edu:scratch/hml-project/results/core ./results/
```

Start with `results/core/summary.md`.

## 7. Model comparison (exploratory, 11 networks)

Same design on DINO, CLIP and Stylized-ImageNet ResNet-50, ResNet-18/101, AlexNet, VGG-19, ViT-B/16, DINOv2
and CLIP ViT (see PROPOSAL.md). First copy the updated code over (as in step 1), then once on the login node:

```bash
bash pace/setup.sh          # installs open_clip and downloads the new weights (about 3 GB); safe to rerun
bash pace/submit_models.sh
```

| job | what | asks for |
|---|---|---|
| `numsense-models-prep` | stimuli for all seeds and the photo list (CPU) | 8 CPUs, 2 h |
| `numsense-models` | one array task per model (17 with the untrained ones), all 10 seeds each | 1 GPU, 8 CPUs, 12 h each |
| `numsense-models-photos` | one task per model, photos and permutation test | 1 GPU, 8 CPUs, 8 h each |
| `numsense-aggregate` | tests, `models.csv`, figures, after all succeed | 2 CPUs, 20 min |

`logs/models_<task>_<jobid>.out` starts with the model it runs. A failed model can be rerun alone:
`sbatch --array=<task> --export=ALL,CONFIG=configs/models.yaml pace/models.sbatch`, then
`sbatch --export=ALL,CONFIG=configs/models.yaml pace/aggregate.sbatch`. Results: `results/models/summary.md`
(section *Model comparison*) and `figures/model_comparison.png`. The cached features take about 25 GB
on scratch; check your space with `pace-quota` first, and delete `results/models/seed*/features` once the
summary looks right.

## If something fails

| problem | fix |
|---|---|
| A seed failed or was preempted | `sbatch --array=<seed> pace/core.sbatch`: finished steps are cached |
| `aggregate` is stuck on `DependencyNeverSatisfied` | `scancel` it, rerun the failed job, then `sbatch pace/aggregate.sbatch` |
| Long GPU queue | `sbatch --gres=none pace/core.sbatch`: it also runs on CPU, only slower |
| `weber_w` at its limit in many seeds | raise `per_cell` in `configs/default.yaml`, and say so in the report |
