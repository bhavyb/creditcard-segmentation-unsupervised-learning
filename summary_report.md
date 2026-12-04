# Summary Report: Credit Card Customer Segmentation

## 1. Business problem and dataset
The cards division wants to replace one-size-fits-all upgrades, rewards and limit revisions with offers based on behaviour. The Kaggle CC General dataset has 8,950 active cardholders and 18 columns covering balance, purchases, cash advances, credit limit, payments and tenure. CUST_ID was removed. One missing CREDIT_LIMIT and 313 missing MINIMUM_PAYMENTS values were filled with the median. No duplicate rows were found. About 22.8% of customers never made a purchase, and 26.2% of customers drive 80% of purchase volume.

## 2. Feature engineering and preprocessing
Four behavioural features were added: monthly average purchase, monthly average cash advance, limit usage and payment-to-minimum-payment ratio. These describe intensity and repayment habit rather than raw totals. Monetary and ratio features had long right tails, so they were capped at Q3 + 3×IQR (no rows dropped). Monetary columns and the payment ratio were then transformed with log1p. All 21 features were standardised so that no column dominates distance calculations. PCA would need 9 components for 90% variance and 12 for 95%; clustering used the scaled features.

## 3. Algorithm comparison
K-Means with k=4 gave silhouette 0.196, Davies-Bouldin 1.70 and Calinski-Harabasz 2042. Ward hierarchical clustering gave 0.156, 1.91 and 1656. Average linkage scored higher silhouette only by placing 8,941 customers in one cluster. DBSCAN's best grid result (eps 0.3, min_samples 3) showed silhouette 0.464, but 98.6% of customers were noise. At the k-NN elbow (eps 2.41) it found one cluster and 2.6% noise. DBSCAN therefore does not segment this data well. K-Means is recommended, which matches business intuition. It was stable across five seeds (silhouette 0.1965 ± 0.0001). Silhouette was highest at k=2 (0.236); k=4 was chosen for actionable detail. Separation is modest, so segments overlap.

## 4. Segments
**Premium Active Spenders (1,715):** highest purchases (about 3,232) and credit limit (about 6,763). Offer upgrades and accelerated rewards.

**High-Balance Revolvers (2,322):** high balance (about 2,667) and very low full-payment rate. Offer balance-transfer EMI plans with risk checks.

**Cash-Advance Reliant (2,311):** almost no purchases but about 2,063 in cash advances. Offer cheaper personal loans and monitor risk.

**Light Transactors (2,602):** very low balance (about 145) and modest spending. Use cashback and activation campaigns.

## 5. Next steps
Add income, age, city, merchant category, bureau score, delinquency and monthly history. Use relationship-manager feedback to label a sample and refine segments with semi-supervised learning. Wrap `predict_segment()` in a real-time scoring API, monitor segment drift, and test each offer against a control group before full rollout.
