# Data format

The tool reads transaction data from a CSV file with one row per payment.

## Required columns

| Default name | Content | Notes |
|---|---|---|
| `transaction_id` | Unique identifier for the payment | Read as text. Must be unique and not blank. |
| `date` | Payment date | Any format pandas can parse; `YYYY-MM-DD` is safest. |
| `amount` | Payment amount | Numeric. One currency throughout the file. |
| `vendor_id` | Identifier of the vendor, supplier or payee organisation | Read as text. |

## Label column

| Default name | Content |
|---|---|
| `label` | `1` for a known positive, `0` for a known negative, blank where the outcome is not known |

The benchmark needs this column. What counts as a positive is for the institution to define and record, for example "payment confirmed improper after review". Keep the definition with the report, because precision and recall mean nothing without it.

Leave the label blank where a payment has not been reviewed or the review is not finished. Do not fill unknown outcomes with `0`. The benchmark reports alert counts for every period and withholds precision and recall where too few outcomes are known.

## Other columns

Other columns are ignored by the benchmark, so a file can carry department codes, invoice numbers, payment methods and so on without causing an error.

## Different column names

If your file uses other headers, name them on the command line:

```
tfdbench run --data payments.csv --out out/run \
  --id-col PaymentRef --date-col PaidOn --amount-col GrossAmount \
  --vendor-col SupplierNo --label-col ConfirmedImproper
```

## Checks made when a file is loaded

The loader stops with an explanatory message if a required column is missing, a date or amount cannot be read, an ID is blank or repeated, or the label column holds anything other than `1`, `0` or blank. Rows are then sorted by date.

## Before using real data

- Work inside your institution's approved environment.
- Remove or pseudonymise fields the analysis does not need. The benchmark uses the vendor ID only to group payments, so a consistent pseudonym works as well as the real identifier.
- Do not commit the file, or any output that quotes it, to a public repository. `scored_transactions.csv` contains transaction IDs.
