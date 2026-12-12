# Topic Modeling of Indonesian Hoax Narratives Using IndoBERT and K-Means Clustering

This repository contains the code for the paper *"Topic Modeling of Indonesian Hoax Narratives Using IndoBERT and K-Means Clustering"*, submitted to GITCOIN (Journal of Digital Transformation, Computing, and Intelligence).

The notebook groups archived hoax narratives from TurnBackHoax.id by theme. It encodes each narrative with a pre-trained Sentence-IndoBERT model and clusters the embeddings with K-Means. It also includes the analyses reported in the revised paper: cleaning counts, token counts, the K sweep, cluster keywords and centroid-nearest headlines, a stability check, a TF-IDF baseline, and Figures 1 to 5.

**This repository contains code only. The dataset is not included and must be downloaded from Kaggle (see below).**

## Repository contents

| File | Description |
|---|---|
| `Hoax_Clustering_SentenceBERT_KMeans.ipynb` | Full pipeline (Google Colab notebook, cell outputs cleared) |
| `requirements.txt` | Library versions used in the final run |
| `.gitignore` | Keeps data, embeddings and outputs out of the repository |

## Data

The analysis uses the TurnBackHoax.id subset (`tbh_cleaned_v3.csv`, 11,816 records) of the Kaggle dataset **"Deteksi Berita Hoaks Indo – Dataset"** by M. A. Azis and A. A. Respati:

- URL: https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset
- DOI: 10.34740/kaggle/ds/7385679
- Version used: downloaded on 16 June 2026 (folder *Cleaned Dataset V3*)
- Licence: Custom, research and education only. Commercial use and public redistribution are prohibited.

Because of the licence, this repository does not contain the CSV, the embeddings, or any file with article text. Please do not open issues or pull requests that add data files.

To get the data:

1. Sign in to Kaggle and download the dataset from the URL above.
2. From the *Cleaned Dataset V3* folder, take `tbh_cleaned_v3.csv`.
3. Upload it to your own Google Drive, e.g. `MyDrive/riset_hoaks_revisi/tbh_cleaned_v3.csv`.

## How to run

1. Open the notebook in Google Colab.
2. Set *Runtime → Change runtime type → T4 GPU*.
3. In **Step 2**, set `BASE_DIR` to the Drive folder that contains `tbh_cleaned_v3.csv`. All outputs are written to `BASE_DIR/outputs/`.
4. Run all cells in order (*Runtime → Run all*). Step 2 asks for permission to mount Google Drive.

The embeddings are cached in `outputs/embeddings_indobert.npy`. If you run the notebook again, the embeddings are loaded from the cache and not recomputed. On a T4 GPU, embedding takes a few minutes. The stability check (Step 20) refits K-Means 25 times on the CPU.

Main settings: model `firqaaa/indo-sentence-bert-base` (revision `af8d649e60fbd85b6e1dee7649a749a83996304f`), batch size 64, maximum sequence length 512, no L2 normalization, and `KMeans(random_state=42, n_init=10)` for K = 2 to 10.

## Outputs

Written to `BASE_DIR/outputs/` (not tracked by git):

- `embeddings_indobert.npy`: document embeddings (11,777 × 768)
- `figures/fig1_length_hist.png` … `fig5_pca.png`: Figures 1 to 5 (300 dpi)
- `RESULTS.md`: library versions, data statistics, K sweep, stability, TF-IDF baseline, keywords and headlines per cluster
- `hasil_klaster_hoaks.csv`: cluster assignment for each document. **It contains dataset text: keep it private.**

## Expected key results

| Quantity | Value |
|---|---|
| Documents after cleaning | 11,777 (39 exact duplicates removed) |
| Tokens per document | mean 78.2, median 61, max 840; 10 documents > 512 |
| Selected K (highest Silhouette, K = 2 to 10) | 7 |
| Silhouette at K = 7 (Euclidean / cosine) | 0.0592 / 0.1106 |
| WCSS at K = 7 | 3,681,592.25 |
| Cluster sizes (C0 to C6) | 665, 2285, 1441, 1336, 3502, 1281, 1267 |
| PCA variance explained (2 components) | 13.69% |
| Stability: ARI over 5 other seeds | 0.9839 to 0.9942 |
| Stability: ARI over 20 × 80% subsamples | mean 0.9739 (SD 0.0065) |
| TF-IDF baseline Silhouette (K = 2 to 10) | 0.0046 to 0.0103 |

The figures were obtained on Google Colab with an NVIDIA T4 GPU and Python 3.13.18. Other hardware or library versions may give slightly different values or a different cluster numbering.

## Citation

If you use this code, please cite the paper (citation details will be added after publication) and the data sources:

- M. A. Azis and A. A. Respati, "Deteksi Berita Hoaks Indo – Dataset," Kaggle, 2026, doi: 10.34740/kaggle/ds/7385679.
- M. A. Azis, S. Sucipto, and A. Ristyawan, "Improving Indonesian long-text hoax detection using an overlapping sliding window with IndoBERT," *Inform: Jurnal Ilmiah Bidang Teknologi Informasi dan Komunikasi*, vol. 11, no. 2, pp. 204–212, Jul. 2026, doi: 10.25139/inform.v11i2.12042.

The original articles are the work of TurnBackHoax.id/MAFINDO.

## Licence

The code in this repository is released under the MIT License (add a `LICENSE` file before publishing). This licence covers the code only. The dataset remains under its own Kaggle licence.
