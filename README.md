# IoT Sensor Data Prediction – AWS SageMaker + XGBoost

This project demonstrates an **end-to-end AWS machine learning pipeline** using IoT sensor data.  
The pipeline includes:
- Data upload to **Amazon S3**
- Data cleaning and feature processing with **AWS Glue**
- Model training using **Amazon SageMaker** (XGBoost)
- Model deployment to a **SageMaker Endpoint**
- Real-time predictions using the AWS CLI
![alt text](image.png)
---
```
~ $ # 1. Create a CSV file with your input row
~ $ echo "58.0,14,6" > input.csv
~ $ 
~ $ # 2. Invoke the SageMaker endpoint using that file
~ $ aws sagemaker-runtime invoke-endpoint \
>     --endpoint-name free-tier-iot-xgb-endpoint \
>     --body fileb://input.csv \
>     --content-type text/csv \
>     result.csv

{
    "ContentType": "text/csv; charset=utf-8",
    "InvokedProductionVariant": "default-variant-name"
}
~ $ 
~ $ # 3. View the prediction
~ $ cat result.csv
18.899415969848633
```
## 🚀 Project Workflow

1. **Generate & Upload Data**
   - Generate sample IoT dataset containing:
     ```
     timestamp, temperature, humidity
     ```
   - Upload to S3 using AWS CLI:
     ```bash
     aws s3 cp local_file.csv s3://your-bucket-name/
     ```
![alt text](image-1.png)

2. **Data Processing in AWS Glue**
   - **Job 1:** Clean raw data.
   - **Job 2:** Aggregate in 5-min windows, compute:
     - Avg temperature
     - Avg humidity
   - Output: CSV/Parquet saved back to S3.

3. **Model Training**
   - Train XGBoost model in SageMaker.
   - Save trained model artifacts to S3.

4. **Model Deployment**
   - Deploy model to SageMaker endpoint (`free-tier-iot-xgb-endpoint`).

5. **Invoke Endpoint for Predictions**
   - Provide sample input CSV:  
     ```
     humidity, hour_of_day, day_of_week
     ```
![alt text](image-2.png)
---

## 📌 How to Run Prediction
![alt text](image-3.png)
### 1️⃣ Create a sample input file
```bash
echo "58.0,14,6" > input.csv
```
Here:
- **58.0** → Avg humidity
- **14**   → Hour of day (2 PM)
- **6**    → Day of week (Sunday if 0 = Monday)

---

### 2️⃣ Invoke the deployed endpoint
```bash
aws sagemaker-runtime invoke-endpoint     --endpoint-name free-tier-iot-xgb-endpoint     --body fileb://input.csv     --content-type text/csv     result.csv
```

---

### 3️⃣ View the prediction
```bash
cat result.csv
```
**Example output:**
```
18.899415969848633
```
This is the predicted **average temperature (°C)** for the given inputs.

---
![A](image-4.png)
## ✅ Requirements
- AWS Account with SageMaker, S3, and Glue permissions
- AWS CLI installed & configured (`aws configure`)
- SageMaker endpoint deployed and running

---

## 🗂 Project Structure
```
.
├── README.md          # Project documentation
├── input.csv          # Sample input for prediction
└── result.csv         # Model prediction output
```

---

## 📌 Notes
- Use smallest instances for Glue and SageMaker to stay within **Free Tier**.
- Update the endpoint name in commands to match your SageMaker deployment.
- For reproducibility, keep data format consistent with training data.

---

## 🖥 One-Command Demo
If everything is already set up and the endpoint is deployed, you can run:

```bash
echo "58.0,14,6" > input.csv && aws sagemaker-runtime invoke-endpoint     --endpoint-name free-tier-iot-xgb-endpoint     --body fileb://input.csv     --content-type text/csv     result.csv && cat result.csv
```

This will:
1. Create the input file
2. Invoke the SageMaker endpoint
3. Display the prediction result
