# Kaggle and Hugging Face setup

Everything here stays **private**. The Runyon source text and anything derived from it
(training data, the fine-tuned model) never go into this public repository.

## 1. One-time account setup

**Kaggle**
1. Phone-verify your account (Settings → Phone verification). Kaggle requires it for GPUs.
2. Create an API token (Settings → API → Create New Token). Save the downloaded
   `kaggle.json` to `C:\Users\<you>\.kaggle\kaggle.json`. It's git-ignored, but never copy
   it into the repo anyway.

**Hugging Face**
1. Create an access token with **Write** permission (Settings → Access Tokens).
2. You'll paste it into the Kaggle notebook as a secret named `HF_TOKEN` (section 4).
   Never write the token into a notebook cell.

The base model, Qwen3-8B, is ungated, so no model access request is needed.

## 2. Upload the source text (private, once)

1. Put `Damon Runyon Omnibus.html` and the `Damon Runyon Omnibus_files` folder into one zip.
   Leave out the PDF; it's only a backup.
2. On kaggle.com, go to **Datasets → + New Dataset**, then drag in the zip.
3. Title it **Runyon Omnibus Source**, so its address ends in `runyon-omnibus-source`.
4. Check that visibility says **Private**, then click **Create**.

## 3. Upload the training data (private, after the dataset is built)

From the repository folder, with `kaggle.json` in place:

```powershell
.venv\Scripts\python -m scripts.build_dataset data --kaggle-user <your-kaggle-username>
.venv\Scripts\kaggle datasets create -p data\kaggle --dir-mode zip
.venv\Scripts\kaggle datasets list --mine
```

`kaggle datasets create` makes the dataset private unless `--public` is passed. Never pass it.
The last command should list `runyon-training-data`. Confirm on its web page that it says
**Private**. To upload a changed version later:

```powershell
.venv\Scripts\kaggle datasets version -p data\kaggle -m "describe the change" --dir-mode zip
```

## 4. Notebook setup

In each notebook (`notebooks/train.ipynb`, `notebooks/generate_export.ipynb`):

1. **Add Input** → your private `runyon-training-data` dataset.
2. **Settings → Accelerator → GPU T4 x2** (or P100). **Internet: On** (for installing
   packages and pushing to Hugging Face).
3. **Add-ons → Secrets → Add a secret** named `HF_TOKEN`, with your Hugging Face write
   token as the value. Turn it on for the notebook.
4. Kaggle sessions stop after 12 hours, and the free quota is about 30 GPU-hours a week.
   The training notebook saves a checkpoint every epoch, so a timeout doesn't lose
   finished work.

## 5. Hugging Face model repos (private)

The notebooks create these as **private** if they don't exist:
- `<hf-user>/runyon-qwen3-8b-lora`: the LoRA adapter
- `<hf-user>/runyon-qwen3-8b-gguf`: Q5_K_M and Q8_0 GGUF files for running locally
