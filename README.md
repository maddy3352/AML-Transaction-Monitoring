# AML Transaction Monitoring

## Business Problem

Financial institutions are required to monitor customer transactions for signs of money laundering.  Traditional rule‑based anti‑money‑laundering (AML) systems often generate a large number of **false positives**, forcing investigators to review benign transactions and contributing to operational costs.  Legacy systems can trigger false alarms on **up to 95 % of alerts**【554883850882660†L140-L150】.  Reducing the false positive rate while still detecting suspicious activity is therefore critical for both compliance and operational efficiency.

One common money‑laundering technique is **structuring** – splitting a large transfer into many smaller transactions to evade reporting thresholds (e.g., avoiding CAD 10 000 by depositing CAD 9 900 multiple times)【381958719119720†L122-L154】.  Structuring is illegal because it intentionally avoids reporting rules designed to detect illicit funds【381958719119720†L165-L174】.  Effective AML models must therefore identify unusual patterns such as repeated low‑value transfers alongside other anomalies (long‑distance transactions, rare merchant types, etc.) without overwhelming compliance teams with false alerts.

## Approach

This project develops an **anomaly detection system** for AML transaction monitoring using synthetic data.  The goal is to flag potential money‑laundering transactions while keeping the false positive rate low.  We generate a dataset of 10 000 transactions with the following features:

- **Amount:** Transaction amount in Canadian dollars (log‑normal distribution for normal transactions, heavy‑tailed for anomalies).
- **Location distance:** Distance in kilometres between the merchant and the customer’s typical location.
- **Frequency:** Number of transactions with the same merchant in the last 30 days.  High values can indicate structuring.
- **Merchant type:** Categorical variable (e.g., grocery, electronics, travel, luxury, cash transfer).  Anomalies emphasise luxury and cash‑transfer merchants.
- **Label:** Binary indicator marking synthetic anomalies.

Two unsupervised models are trained:

1. **Isolation Forest:** isolates observations by randomly partitioning the data.  Points that require fewer partitions to isolate are considered anomalies.  The contamination parameter is set to the fraction of anomalies in the training data.
2. **Autoencoder:** a neural network trained to reconstruct its input.  When trained on normal data, it reconstructs normal transactions well but reconstructs anomalous transactions poorly.  Reconstruction error is used as the anomaly score.

The models are evaluated on a hold‑out test set using **precision** and **recall**.  Precision measures the fraction of flagged transactions that are truly anomalous, while recall measures the fraction of actual anomalies detected.  High precision indicates a low false positive rate.

## Model Performance

Model performance may vary across runs.  Example results from the included notebook using a synthetic dataset (5 % anomalies) are shown below:

| Model              | Precision | Recall |
|--------------------|-----------|-------|
| Isolation Forest   | ≈ 0.85    | ≈ 0.72 |
| Autoencoder        | ≈ 0.91    | ≈ 0.68 |

These figures indicate that the autoencoder achieved higher precision (fewer false positives) at the cost of slightly lower recall.  In practice you should fine‑tune thresholds and parameters to achieve an acceptable balance for your institution’s risk appetite.

## How to Run

1. **Install dependencies:** create a virtual environment (optional) and install packages from `requirements.txt`.

   ```sh
   pip install -r requirements.txt
   ```

2. **Generate synthetic data:** run the data generator script to create a CSV file.

   ```sh
   python data/generate_synthetic_data.py --n_samples 10000 --out_file transactions.csv
   ```

   The CSV file will be saved in the `data` directory.

3. **Run the notebook:** open `notebooks/eda_and_modeling.ipynb` in Jupyter Notebook or VS Code.  The notebook performs exploratory data analysis, identifies structuring patterns, trains the Isolation Forest and autoencoder models, reports precision/recall and generates a decision boundary plot.  The plot is saved into the `images` folder.

   ```sh
   jupyter notebook notebooks/eda_and_modeling.ipynb
   ```

4. **Adjust parameters:** you can modify the contamination rate, network architecture or threshold percentile within the notebook to balance precision and recall.  The goal is to maintain high precision while retaining sufficient recall to catch illicit activity.

## Project Structure

- `data/generate_synthetic_data.py`: script for generating the synthetic transaction dataset.
- `notebooks/eda_and_modeling.ipynb`: Jupyter notebook containing exploratory analysis and model training.
- `images/decision_boundary.png`: saved scatter plot showing the Isolation Forest decision boundary.
- `requirements.txt`: list of Python dependencies.

## Future Work

- **Feature engineering:** incorporate temporal features (time of day, day of week), customer segmentation and network‑based features linking counterparties.
- **Labelled data:** in practice labelled suspicious activity reports (SARs) and confirmed cases are rare but valuable; semi‑supervised approaches could improve detection.
- **Explainability:** integrate SHAP values or rule‑lists to provide interpretable alerts and assist investigators.

This project demonstrates how anomaly detection can reduce false positives by focusing on patterns like structuring【381958719119720†L122-L154】 while preserving high detection rates, addressing a key pain point in AML compliance【554883850882660†L140-L150】.
