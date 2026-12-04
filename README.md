# Sequential Recommendation on Online Retail II

Next-item recommendation from customer purchase histories on the Online Retail II dataset. The project compares a most-popular baseline, a personal-history baseline, an item-to-item (Markov-style) model and a small GRU sequence model, using a time-based split and top-K metrics, and reports results overall and for new versus repeat customers.

Everything runs in one Google Colab notebook: [`notebooks/sequential_recommendation_online_retail.ipynb`](notebooks/sequential_recommendation_online_retail.ipynb). It runs on a free CPU runtime in roughly 10 to 20 minutes.

## Task

For each customer, the history is their earlier invoices. The model returns a top-10 list of products, and the invoice that follows is the ground truth. Each test invoice is one case, and every product in it counts as one target. Products in the same invoice are never used as history for each other.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), transactions of a UK online retailer from 2009-12-01 to 2011-12-09. The raw data is not included in this repository.

Cleaning removes rows with no customer ID, cancelled invoices, rows with quantity or price of 0 or less, and non-product stock codes (postage, fees, manual adjustments). Every line of an invoice is assigned the invoice's first timestamp.

| After cleaning | Count |
|---|---|
| Invoice lines | 802,632 |
| Customers | 5,852 |
| Invoices | 36,594 |
| Distinct stock codes | 4,619 |
| Product vocabulary (at least 5 training purchases) | 4,117 |

## Evaluation design

- **Time-based split by invoice date.** Train up to 2011-10-14. Validation 2011-10-15 to 2011-11-11 (1,978 invoices, 1,414 customers). Test 2011-11-12 to 2011-12-09 (2,454 invoices, 1,527 customers).
- **History** is every earlier invoice of the customer, including earlier validation or test invoices.
- **Repeat items count as hits.** Retail customers often rebuy the same product, so excluding rebought items would distort the task.
- **Targets outside the vocabulary count as misses** (4.9% of test items).
- **Metrics:** HR@5, HR@10 and NDCG@10. Confidence intervals (95%) come from a bootstrap that resamples whole customers, since items from one customer are correlated.
- **New customers** are those whose first purchase falls inside the test window (133 customers, 172 invoices; their first invoice has no history). **Repeat customers** have history before the window (1,394 customers).
- **No tuning on the test set.** All settings were chosen on validation, using models trained on the training split only. The final models were refit on train plus validation with the settings fixed, and the test set was scored once.

## Models

1. **Popularity:** the same top-10 list for everyone, computed with an exponential recency weighting (7-day half-life, chosen on validation).
2. **Personal history:** the customer's own most-bought products, with older invoices down-weighted (decay 0.9 per invoice), filled with the popular list when there are fewer than 10.
3. **Item-to-item (Markov-style):** transition counts from each product in one invoice to the products in the customer's next invoice. Scores are normalised, and used both alone and blended with personal history (weight 0.25).
4. **GRU:** each invoice becomes the mean of its product embeddings (64 dimensions), a GRU (128 units) reads the last 10 invoices, and a softmax over all products is trained with a soft cross-entropy against the next invoice (dropout 0.3, early stopping on validation, 19 epochs). Used alone and blended with personal history (weight 0.25).

## Results (test set)

HR@10 and NDCG@10, K = 10.

| Model | All HR@10 | All NDCG@10 | New HR@10 | New NDCG@10 | Repeat HR@10 | Repeat NDCG@10 |
|---|---|---|---|---|---|---|
| Popularity | 0.0402 | 0.0207 | 0.0294 | 0.0155 | 0.0411 | 0.0212 |
| Personal history | 0.0866 | 0.0427 | 0.0493 | 0.0240 | 0.0899 | 0.0443 |
| Item-to-item alone | 0.0659 | 0.0328 | 0.0354 | 0.0181 | 0.0685 | 0.0340 |
| GRU alone | 0.0670 | 0.0346 | 0.0361 | 0.0187 | 0.0696 | 0.0360 |
| Personal + item-to-item | 0.0912 | 0.0453 | 0.0520 | 0.0257 | 0.0946 | 0.0470 |
| Personal + GRU | **0.0923** | **0.0460** | 0.0511 | 0.0260 | **0.0958** | **0.0478** |

95% confidence intervals for all customers (HR@10): popularity 0.0370 to 0.0436, personal history 0.0790 to 0.0944, personal + item-to-item 0.0832 to 0.0992, personal + GRU 0.0842 to 0.1007. For new customers the intervals are much wider (for example personal + GRU: 0.0344 to 0.0739), because there are only 133 of them. All intervals are in the notebook output.

Paired differences on the same test invoices (HR@10, 95% interval, customers resampled):

| Comparison | Difference | Interval |
|---|---|---|
| Personal history minus popularity | +0.0464 | 0.0409 to 0.0526 |
| Personal + item-to-item minus personal history | +0.0046 | 0.0033 to 0.0059 |
| Personal + GRU minus personal history | +0.0056 | 0.0043 to 0.0070 |
| Personal + GRU minus personal + item-to-item | +0.0010 | -0.0000 to 0.0021 |

## What the results show

- Rebuying is the main signal. Recommending a customer's own previous products roughly doubles the hit rate of the popularity baseline.
- Both learned models add a small but clear gain on top of personal history (about 5% and 7% relative in HR@10), and the paired intervals exclude zero.
- Alone, the item-to-item model and the GRU are about equal and well below personal history.
- The GRU blend is slightly ahead of the item-to-item blend, but the difference is tiny (the HR@10 interval touches zero), so the two are practically similar on this dataset.
- For new customers the sample is too small to separate the learned models from personal history; only the gain over popularity is clear.

## Limitations

- The test window (2011-11-12 to 2011-12-09) is the Christmas peak season, so test behaviour may not generalise to other periods.
- One retailer and about 5,800 customers. The GRU was trained on only about 28,000 examples, which limits what a neural model can learn.
- Only 133 new customers in the test window, so the new-customer results have wide intervals.
- Absolute scores are low by construction: each product in an invoice is scored separately against a top-10 list from a 4,117-product vocabulary, so a perfect score is impossible. Compare models with each other, not with results from other setups.
- A small hyperparameter search on a single validation window, and a single GRU training seed.
- Within an invoice the products have no real order, quantity, price, country and text description are not used, and products with fewer than 5 training purchases cannot be recommended.

## Reproducing

1. Download Online Retail II and save it as a CSV with the columns `Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country` at `data_raw/online_retail_ii.csv` in your Google Drive project folder. The UCI release is an Excel file, so convert it to CSV first.
2. Open the notebook in Google Colab. The Drive folder paths and the cell that copies the raw file are specific to the author's Drive layout, so adjust the `BASE` path and the copy step to match yours.
3. Run all cells. A fresh restart-and-run-all reproduces the table above exactly.

## Repository layout

```
notebooks/   the Colab notebook
data_raw/, data_processed/, outputs/   kept on Google Drive, not committed
```

## License

MIT. See the dataset page for the terms of the Online Retail II data.
