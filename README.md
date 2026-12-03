# Healthcare / Health Education Generative AI

**Student:** Sivabalan A  
**Register number:** 2548426  
**Class:** 5MDS B  
**Domain:** Healthcare / Health Education

## 1. Project Overview

This academic project explores generative AI for healthcare education through two experimental subsections:

1. **Text Generation and Understanding:** builds a healthcare text corpus from public MedlinePlus health-topic material and student-written sentences; compares GPT-2 BPE and BERT WordPiece tokenisation; studies GPT-2 text decoding and fine-tuning; and uses BERT sentence embeddings for semantic similarity and domain classification.
2. **Image Generation and Analysis:** uses OrganCMNIST from MedMNIST v2 to explore image preprocessing, GANs, class-conditional DCGAN, a convolutional VAE, forward diffusion, and image evaluation.

The two subsections are connected by reusing five healthcare illustration prompts prepared during the text-generation work in the optional Stable Diffusion experiment. This is a **prompt-reuse integration**. It is not a jointly trained text-image model, and it does not imply that GPT-2 text is fed into the DCGAN or VAE.

> **Educational-use notice:** This project is not a medical device or clinical decision-support system. Its generated text and images must not be used for diagnosis, treatment, prescriptions, screening, triage, or other clinical decisions.

## 2. Objectives

- Prepare and clean a healthcare text corpus from public health-topic pages and student-written sentences.
- Split the corpus into training, validation, and test subsets using an 80/10/10 split.
- Compare GPT-2 BPE and BERT WordPiece tokenisation.
- Compare greedy and top-k text decoding at different temperatures.
- Fine-tune GPT-2 small and compare validation perplexity before and after training.
- Generate BERT sentence embeddings and analyse semantic similarity and novelty.
- Train a logistic-regression classifier to distinguish healthcare-domain text from comparison text.
- Preprocess OrganCMNIST images and inspect the class distribution.
- Implement a GAN baseline and a class-conditional DCGAN.
- Train a convolutional VAE and inspect reconstruction and latent-space outputs.
- Visualise the forward diffusion/noising process with the assigned schedule.
- Evaluate real-image classification and inspect generated-image similarity.

## 3. Project Workflow

```text
MedlinePlus health-topic pages + student-written sentences
                         |
                  Text cleaning
                         |
                  80 / 10 / 10 split
                         |
       +-----------------+----------------------+
       |                 |                      |
  GPT-2 tokeniser   GPT-2 decoding         BERT tokeniser
       |                 |                      |
  Token comparison   Fine-tuning          Sentence embeddings
       |                 |                      |
       +---------- Five illustration prompts --+
                              |
                    Optional Stable Diffusion
                              |
OrganCMNIST --> preprocessing --> GAN / Conditional DCGAN
                              --> Convolutional VAE
                              --> Forward diffusion
                              --> CNN and similarity checks
```

## 4. Subsection 1 – Text Generation and Understanding

### 4.1 Corpus and preprocessing

- **Source:** MedlinePlus health-topic pages (public resource of the U.S. National Library of Medicine).
- Add at least 50 student-written healthcare sentences, as required by the assignment.
- Clean extracted text, remove duplicate or unsuitable entries, and prepare sentence-level records.
- Split the resulting corpus into train, validation, and test subsets in an 80/10/10 ratio using seed `8426`.
- The assignment specifies a target of at least 800 corpus sentences. Record the actual count from the executed notebook.

### 4.2 Tokenisation comparison

Compare:
- GPT-2 Byte Pair Encoding (BPE)
- BERT WordPiece

Record token counts for the same healthcare sentences and inspect how domain-specific terms are split into subword units.

### 4.3 GPT-2 decoding study

Use pretrained GPT-2 small to compare greedy decoding and top-k sampling. Assigned settings:

| Parameter | Assigned value |
|---|---:|
| Top-k | 40 |
| Temperatures | 0.5, 1.0, 1.5 |
| Generations | 5 per required setting |
| Random seed | 8426 |

Report Distinct-2, repetition-related statistics, and a qualitative discussion of coherence. Do not infer quality from a diversity score alone.

### 4.4 GPT-2 fine-tuning

Fine-tune GPT-2 small on the training split. Assigned settings:

| Parameter | Assigned value |
|---|---:|
| Learning rate | 5e-5 |
| Epochs | 1 |
| Train / validation / test split | 80 / 10 / 10 |
| Random seed | 8426 |

Report validation perplexity before and after fine-tuning using the actual notebook output. Compare generations from the base and fine-tuned models using the same prompts.

### 4.5 BERT analysis

- Encode sentences with pretrained BERT.
- Use attention-mask-aware mean pooling for sentence embeddings.
- Calculate cosine similarity and show a similarity heatmap.
- Compare generated sentences with training sentences as a novelty check.
- Train and evaluate a logistic-regression classifier for on-domain versus comparison sentences.
- Record the actual held-out test accuracy; the assignment target is at least 75%.

## 5. Subsection 2 – Image Generation and Analysis

### 5.1 Dataset

- **Dataset:** OrganCMNIST from MedMNIST v2.
- **Classes:** 11 organ classes.
- **View:** Coronal.
- **Image resolution:** 64 × 64.
- **Training image subset:** 1,000 images, or the full training split if it contains fewer images.
- **Random seed:** 8426.

Inspect the dataset documentation and the notebook's class mapping before interpreting class labels.

### 5.2 GAN and conditional DCGAN

The project includes a fully connected GAN baseline and a class-conditional DCGAN. The assigned personal twist is **Conditional GAN**: provide class labels to the generator and discriminator and display a ten-sample grid for every class.

| Parameter | Assigned value |
|---|---:|
| DCGAN latent dimension | 128 |
| Number of classes | 11 |
| Samples to display | 10 per class |

Track generator and discriminator losses. Discuss visible sample quality, class consistency, instability, and possible mode collapse only where supported by the actual outputs.

### 5.3 Convolutional VAE

Train a convolutional variational autoencoder and show reconstructions, a two-dimensional latent-space view, and interpolation between classes.

| Parameter | Assigned value |
|---|---:|
| VAE beta (KL weight) | 2.0 |

The VAE objective combines reconstruction loss and weighted KL divergence. Include actual loss values and generated visualisations from the notebook.

### 5.4 Forward diffusion

Implement and visualise the forward noising equation:

\[
x_t = \sqrt{\bar{\alpha}_t}\,x_0 +
\sqrt{1-\bar{\alpha}_t}\,\epsilon
\]

| Parameter | Assigned value |
|---|---|
| Diffusion steps | 250 |
| Noise schedule | Cosine |

Show the original image and selected progressively noised timesteps. This experiment demonstrates the forward noising process; do not describe it as a complete trained reverse diffusion model unless one has actually been implemented.

### 5.5 Optional Stable Diffusion prompt experiment

Reuse the five healthcare illustration prompts prepared in Subsection 1. The assignment settings include guidance scales `3` and `7.5` and inference-step settings `25` and `50`.

Stable Diffusion is optional and may require model access approval, downloads, and substantial compute. Do not claim that images were generated unless this optional experiment completed successfully. It is a pretrained general-purpose model, not a model fine-tuned on OrganCMNIST.

### 5.6 Evaluation

- Train a small CNN classifier on real OrganCMNIST training images and evaluate on the real held-out test split.
- Record actual test accuracy; the assignment target is at least 75%.
- Use classifier predictions to inspect generated images, while explaining that classifier confidence is not medical validation.
- Compare up to 50 generated images with reference training images using the notebook's nearest-image similarity method.
- Treat pixel-based cosine similarity as a limited screening measure, not proof of originality, privacy, or absence of memorisation.

## 6. Integration Between the Subsections

The integration is achieved by transferring the five detailed healthcare illustration prompts created in the text subsection to the optional Stable Diffusion generation stage in the image subsection.

- Keep the prompts in a shared list or saved file.
- Pass the same five prompts to the optional image-generation code.
- Record the prompt and generation settings alongside any outputs.
- If Stable Diffusion is not run, document the prompt hand-off and clearly state that image generation through this optional stage was not executed.

The DCGAN and VAE experiments remain image-only models trained on OrganCMNIST; they do not consume the text prompts.

## 7. Assigned Parameter Summary

| Parameter | Value |
|---|---|
| Student seed | 8426 |
| GPT-2 top-k | 40 |
| GPT-2 temperatures | 0.5, 1.0, 1.5 |
| GPT-2 fine-tuning learning rate | 5e-5 |
| GPT-2 fine-tuning epochs | 1 |
| Text split | 80 / 10 / 10 |
| Image dataset | OrganCMNIST |
| OrganCMNIST classes | 11 |
| Image view | Coronal |
| Image resolution | 64 × 64 |
| Training image subset | 1,000 |
| DCGAN latent dimension | 128 |
| VAE beta | 2.0 |
| Personal twist | Conditional GAN; 10-sample grid per class |
| Diffusion steps | 250 |
| Noise schedule | Cosine |
| Stable Diffusion guidance scales | 3 and 7.5 (optional) |
| Stable Diffusion inference steps | 25 and 50 (optional) |

## 8. Data Sources and References

- **MedlinePlus Health Topics:** https://medlineplus.gov/healthtopics.html
- **MedMNIST project and dataset information:** https://medmnist.com/
- **MedMNIST v2 paper:** https://doi.org/10.1038/s41597-022-01721-8
- **Hugging Face Transformers:** https://huggingface.co/docs/transformers
- **Hugging Face Diffusers:** https://huggingface.co/docs/diffusers
- **PyTorch documentation:** https://pytorch.org/docs/stable/index.html

Follow the dataset, model, and software licences and cite sources according to institutional requirements.

## 9. Environment Setup

The exact package versions and notebook filenames depend on the environment used. Check the imports in your notebooks and install compatible versions rather than assuming a particular version set.

A typical Python environment can be created with:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install the libraries required by the notebooks. A typical starting set is:

```bash
pip install torch torchvision transformers datasets tokenizers \
    medmnist numpy pandas matplotlib seaborn scikit-learn \
    pillow tqdm requests beautifulsoup4
```

Depending on the notebook, additional packages may be required for evaluation, progress displays, or optional Stable Diffusion. For Stable Diffusion, consult the current Hugging Face Diffusers installation instructions and confirm that the runtime has sufficient GPU memory and permitted model access.

> Package versions, CUDA compatibility, model access requirements, and hardware availability can change. Save the working environment details used for the final run.

## 10. Running the Project

1. Open the text-generation notebook in Jupyter or Google Colab.
2. Run the corpus collection and cleaning cells. Check the final sentence count and split sizes.
3. Run tokeniser comparison, GPT-2 decoding, fine-tuning, and BERT analysis.
4. Save the five healthcare illustration prompts.
5. Open the image-generation notebook and load OrganCMNIST.
6. Verify class labels, image resolution, training subset size, and seed.
7. Run the GAN, conditional DCGAN, VAE, and forward diffusion experiments.
8. Run the optional Stable Diffusion prompt stage only if the required model access and compute are available.
9. Train and evaluate the CNN on the real dataset split.
10. Run the generated-image similarity check and save the actual outputs.
11. Record metrics, package versions, execution notes, and any cells that could not be completed.

Run notebooks from top to bottom where practical so that variables and saved artefacts are created in the correct order. Use the exact notebook filenames present in your project folder.

## 11. Expected Outputs to Save

The following are useful output artefacts to retain if produced by the executed notebooks:

- Cleaned healthcare corpus and train/validation/test split files.
- GPT-2 and BERT tokenisation comparison.
- GPT-2 generations for the decoding settings.
- Fine-tuned GPT-2 checkpoint and before/after perplexity results.
- BERT similarity heatmap, nearest-sentence results, and classifier metrics.
- Five healthcare illustration prompts.
- OrganCMNIST class-balance chart and sample grid.
- GAN and conditional DCGAN checkpoints, loss curves, and per-class sample grids.
- VAE reconstruction examples, losses, latent-space visualisation, and interpolation.
- Forward diffusion timestep visualisations.
- Stable Diffusion images, if the optional experiment was completed.
- CNN training history and real test-set evaluation.
- Generated-image nearest-training-image similarity results.

Do not include empty, fabricated, or unverified outputs in the final submission.

## 12. Results Record

Fill this table using values and observations from the actual executed notebooks.

| Experiment | Result to record |
|---|---|
| Corpus | Actual sentence count and split sizes |
| Tokenisation | Token counts for the same sentences |
| GPT-2 decoding | Distinct-2, repetition statistics, and observations |
| GPT-2 fine-tuning | Validation perplexity before and after |
| BERT domain classifier | Held-out test accuracy |
| Conditional DCGAN | Loss behaviour and per-class sample observations |
| VAE | Reconstruction and KL losses; visual observations |
| Forward diffusion | Observations at selected timesteps |
| Stable Diffusion | Actual outputs and settings, or “not executed” |
| CNN | Real held-out test accuracy |
| Similarity check | Actual nearest-image similarity observations |

## 13. Limitations

- A small project corpus cannot represent the full range of healthcare language.
- Language-model generations may be inaccurate, incomplete, or misleading.
- Perplexity, diversity, and similarity metrics do not establish factual or clinical correctness.
- OrganCMNIST is a benchmark dataset and does not represent every patient population or imaging environment.
- Small image resolution can remove important visual detail.
- GANs can be unstable and may fail to represent all classes.
- VAE outputs may be blurry or simplified.
- Forward diffusion visualisation alone is not a complete generative diffusion system.
- Stable Diffusion is optional and is not clinically validated for this task.
- CNN classification and nearest-image similarity are limited evaluation methods, not clinical validation or a complete privacy audit.

## 14. Responsible Use

This project is strictly for academic and educational exploration of generative AI. Do not use generated text or images for diagnosis, treatment, prescriptions, screening, triage, or clinical decisions. Generated images may contain inaccurate anatomy. Verify healthcare statements against authoritative sources and clearly label synthetic images.

## 15. Reproducibility

- Use the assigned seed `8426` wherever the notebook exposes a random-seed setting.
- Record Python, PyTorch, Transformers, MedMNIST, and other relevant package versions.
- Record whether CPU or GPU was used and note GPU/runtime limitations.
- Save model checkpoints, metrics, prompts, and output images.
- Record any skipped cells, download failures, or optional experiments that were not completed.
- Small differences can occur across hardware, library versions, and nondeterministic GPU operations.

## 16. AI Use Disclosure

See [`AI_USE.md`](AI_USE.md) for the AI assistance declaration and student verification checklist. Edit that file so it truthfully reflects the tools used and the work personally completed, in accordance with university policy.
