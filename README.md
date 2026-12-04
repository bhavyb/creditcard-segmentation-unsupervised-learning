# Credit Card Customer Segmentation (Unsupervised Learning)

Behavioural segmentation of 8,950 credit cardholders using K-Means, Agglomerative Clustering and DBSCAN.

**Dataset:** https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

## How to run
```
pip install -r requirements.txt
jupyter notebook CreditCardSegmentation_UnsupervisedLearning.ipynb
```
Keep `CC_GENERAL.csv` in the same folder, then choose Run All.

## Files
| File | Purpose |
|---|---|
| `CreditCardSegmentation_UnsupervisedLearning.ipynb` | Full executed notebook |
| `cc_scaler.pkl` | Saved StandardScaler |
| `cc_segmentation_model.pkl` | Saved K-Means model |
| `cc_preprocess.pkl` | Medians, caps, column order and persona names |
| `summary_report.md` | Short report |
| `requirements.txt` | Libraries |
| `screenshots/` | All plots used below |

## Plots and explanation

## Step 1: Exploratory Data Analysis

### Plot 1: Histograms of money columns
![Histograms of money columns](screenshots/01_histograms.png)

- **What it shows:** Distribution of BALANCE, PURCHASES, CASH_ADVANCE, CREDIT_LIMIT and PAYMENTS on a log x-axis. Zeros are hidden and counted in each title.
- **Observation:** Values spread over several powers of ten. 2,044 customers have zero purchases and 4,628 have zero cash advance. CREDIT_LIMIT has separate spikes.
- **Meaning:** The raw data is very uneven, so transformation is needed. Credit limits are usually given in round amounts.

### Plot 2: TENURE boxplot
![TENURE boxplot](screenshots/02_tenure_boxplot.png)

- **What it shows:** How many months each customer has held the card.
- **Observation:** The box is squeezed at 12 months; values from 6 to 11 appear as outlier points.
- **Meaning:** Most customers have a 12-month tenure, so TENURE separates customers only a little.

### Plot 3: Correlation heatmap
![Correlation heatmap](screenshots/03_correlation_heatmap.png)

- **What it shows:** Correlation between all 17 numeric features. Red is positive, blue is negative, darker is stronger.
- **Observation:** PURCHASES and ONEOFF_PURCHASES 0.92; PURCHASES_FREQUENCY and PURCHASES_INSTALLMENTS_FREQUENCY 0.86; CASH_ADVANCE_FREQUENCY and CASH_ADVANCE_TRX 0.80.
- **Meaning:** Some columns carry overlapping information, which is why PCA can reduce the number of dimensions.

### Plot 4: Utilisation ratio (PURCHASES / CREDIT_LIMIT)
![Utilisation ratio (PURCHASES / CREDIT_LIMIT)](screenshots/04_utilisation.png)

- **What it shows:** Purchases compared with the credit limit. Values above 2 are grouped at 2.
- **Observation:** Most customers are near zero; the median is 0.12. A small group is far higher.
- **Meaning:** Many customers use little of their limit for purchases. Total purchases can exceed the limit because they add up over months.

**Other findings:** 22.84% of customers never made a purchase. 26.21% of customers drive 80% of purchases. Of the top 10 cash-advance users, 5 are also high purchasers.

## Step 2: Preprocessing

### Plot 5: Boxplots before capping
![Boxplots before capping](screenshots/05_boxplots_before_capping.png)

- **What it shows:** BALANCE, PURCHASES, CASH_ADVANCE, CREDIT_LIMIT and PAYMENTS (left to right) with raw values.
- **Observation:** Long tails with extreme points, up to about 49,000 in PURCHASES.
- **Meaning:** Extreme values would pull cluster centres towards themselves.

### Plot 6: Boxplots after capping
![Boxplots after capping](screenshots/06_boxplots_after_capping.png)

- **What it shows:** The same columns after capping at Q3 + 3 x IQR.
- **Observation:** Maximum values drop sharply, for example PURCHASES to about 4,322. Points still appear above the whiskers.
- **Meaning:** The remaining points are expected: boxplot whiskers use 1.5 x IQR, but the cap uses 3 x IQR. No rows were removed.

### Plot 7: Histograms before log1p
![Histograms before log1p](screenshots/07_hist_before_log.png)

- **What it shows:** BALANCE, PURCHASES, CASH_ADVANCE and CREDIT_LIMIT (left to right) after capping.
- **Observation:** All are right-skewed. The small bar at the far right of the first three is the capped values.
- **Meaning:** Distance-based algorithms work poorly with such skew.

### Plot 8: Histograms after log1p
![Histograms after log1p](screenshots/08_hist_after_log.png)

- **What it shows:** The same four columns after log(1 + x).
- **Observation:** Skew changes: BALANCE 1.73 to -0.88, PURCHASES 1.79 to -0.81, CASH_ADVANCE 1.69 to 0.24, CREDIT_LIMIT 1.45 to -0.10. Zero spikes remain.
- **Meaning:** Distributions are more symmetrical. Features were then standardised (mean 0, std 1). PCA needs 9 components for 90% variance and 12 for 95%.

## Step 3: K-Means

### Plot 9: Elbow curve and silhouette score
![Elbow curve and silhouette score](screenshots/09_elbow_silhouette.png)

- **What it shows:** Left: inertia for k = 2 to 10. Right: silhouette score for the same k.
- **Observation:** Inertia falls smoothly with a gentle bend around k = 4 to 6. Silhouette is highest at k = 2 (0.236); k = 4 gives 0.196.
- **Meaning:** k = 4 was chosen for four actionable business segments, accepting a lower silhouette.

### Plot 10: K-Means: BALANCE vs PURCHASES
![K-Means: BALANCE vs PURCHASES](screenshots/10_kmeans_balance_purchases.png)

- **What it shows:** Each dot is a customer, coloured by cluster.
- **Observation:** Cluster 3 (red) reaches high purchases. Cluster 2 (green) stays near zero purchases across all balances. Cluster 1 (orange) has higher balances. Cluster 0 is hidden under other points near the origin.
- **Meaning:** Purchases and balance separate spenders from cash users and revolvers.

### Plot 11: K-Means: CREDIT_LIMIT vs CASH_ADVANCE
![K-Means: CREDIT_LIMIT vs CASH_ADVANCE](screenshots/11_kmeans_limit_cash.png)

- **What it shows:** Cash withdrawals compared with credit limit.
- **Observation:** Clusters 1 and 2 take the larger cash advances. Cluster 3 stays low even at high limits.
- **Meaning:** Cash-advance behaviour marks the higher-risk groups.

### Plot 12: K-Means 3D view
![K-Means 3D view](screenshots/12_kmeans_3d.png)

- **What it shows:** BALANCE, PURCHASES and CASH_ADVANCE together. Purchases and cash advance are clipped at 15,000 for readability.
- **Observation:** Red stretches along PURCHASES, green rises along CASH_ADVANCE, orange sits between them.
- **Meaning:** The main behaviour directions are visible, with some overlap. The model uses 21 features, not just these three.

### Cluster personas (K-Means, k=4)
| Cluster | Persona | Customers | Balance | Purchases | Cash advance | Action |
|---|---|---|---|---|---|---|
| 3 | Premium Active Spenders | 1,715 | 1,363 | 3,232 | 173 | Card upgrade and rewards |
| 1 | High-Balance Revolvers | 2,322 | 2,667 | 964 | 1,558 | Balance-transfer EMI with risk checks |
| 2 | Cash-Advance Reliant | 2,311 | 2,205 | 13 | 2,063 | Lower-cost loan and risk monitoring |
| 0 | Light Transactors | 2,602 | 145 | 449 | 30 | Cashback and activation offers |

## Step 4: Agglomerative Clustering

### Plot 13: Ward dendrogram
![Ward dendrogram](screenshots/13_dendrogram.png)

- **What it shows:** The order in which customers are merged into groups. Height is the merge distance.
- **Observation:** A cut at 130.5 crosses four branches. Any cut between 122.6 and 138.4 gives 4 clusters.
- **Meaning:** Four clusters were used, which also allows direct comparison with K-Means.

### Plot 14: Agglomerative: BALANCE vs PURCHASES
![Agglomerative: BALANCE vs PURCHASES](screenshots/14_agg_balance_purchases.png)

- **What it shows:** Customers coloured by hierarchical cluster. Cluster numbers and colours do not match K-Means numbers.
- **Observation:** Cluster 3 (red) is the high spenders, cluster 1 (orange) has almost no purchases, cluster 0 (blue) is in between.
- **Meaning:** Broadly the same behaviour types as K-Means.

### Plot 15: Agglomerative 3D view
![Agglomerative 3D view](screenshots/15_agg_3d.png)

- **What it shows:** The same clusters on three axes.
- **Observation:** Orange rises along CASH_ADVANCE and red stretches along PURCHASES; blue is mixed between them.
- **Meaning:** 79.4% of customers get the same persona as in K-Means (Adjusted Rand Index 0.543).

| Linkage | Silhouette | Cluster sizes |
|---|---|---|
| Ward | 0.156 | 2779, 2531, 2462, 1178 |
| Complete | 0.082 | 5793, 3068, 61, 28 |
| Average | 0.355 | 8941, 6, 2, 1 |

Ward was selected. Average linkage scores higher only because almost everyone falls into one cluster.

## Step 5: DBSCAN

### Plot 16: k-NN distance plot
![k-NN distance plot](screenshots/16_knn_distance.png)

- **What it shows:** Distance from each point to its 4th nearest neighbour, sorted.
- **Observation:** The curve rises slowly, then sharply. The elbow is at eps = 2.41.
- **Meaning:** At eps = 2.41 and min_samples = 5, DBSCAN finds 1 cluster and 236 noise points (2.64%).

### Plot 17: DBSCAN tuning heatmap
![DBSCAN tuning heatmap](screenshots/17_dbscan_heatmap.png)

- **What it shows:** Silhouette score for each eps and min_samples pair. Blank means fewer than 2 clusters.
- **Observation:** The best score is 0.464 at eps = 0.3, min_samples = 3.
- **Meaning:** This score uses only non-noise points: that model marks 98.56% of customers as noise.

### Plot 18: DBSCAN: BALANCE vs PURCHASES
![DBSCAN: BALANCE vs PURCHASES](screenshots/18_dbscan_balance_purchases.png)

- **What it shows:** The best grid model. Grey is noise.
- **Observation:** Almost the whole plot is grey; 22 tiny clusters sit near zero purchases.
- **Meaning:** This model is not useful for segmentation.

### Plot 19: DBSCAN 3D view
![DBSCAN 3D view](screenshots/19_dbscan_3d.png)

- **What it shows:** The same result on three axes.
- **Observation:** Grey noise dominates in every direction.
- **Meaning:** DBSCAN does not find well-separated dense groups with these settings.

## Step 6: Algorithm comparison
| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise |
|---|---|---|---|---|---|
| K-Means (k=4) | 4 | 0.196 | 1.701 | 2042 | 0% |
| Agglomerative (Ward) | 4 | 0.156 | 1.910 | 1656 | 0% |
| DBSCAN (eps 0.3, min 3) | 22 | 0.464* | 0.561* | 466 | 98.6% |
| DBSCAN (eps 2.41, min 5) | 1 | n/a | n/a | n/a | 2.6% |

*Measured on non-noise points only, so not comparable.

**Recommended model: K-Means.** It gives balanced segments and was stable across 5 random seeds (silhouette 0.1965 +/- 0.0001). Separation is modest, so segments overlap.

## Step 7: Pipeline
`predict_segment()` in the notebook applies the same preprocessing to a new cardholder and returns the cluster label and persona.

## Video
Video link: https://drive.google.com/drive/folders/1TeBtMGUH2hxxc55-yUYEStagIlZsNbDd
