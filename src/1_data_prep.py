import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
import urllib.request
import zipfile
import io

# Download from UCI archive (new location)
url = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
print("Downloading dataset...")
response = urllib.request.urlopen(url)
zip_data = zipfile.ZipFile(io.BytesIO(response.read()))
csv_file = [f for f in zip_data.namelist() if f.endswith('.csv')][0]
df = pd.read_csv(zip_data.open(csv_file), sep=';', decimal=',')

# Replace -200 with NaN
df.replace(-200, np.nan, inplace=True)

# Select features
features = ['CO(GT)', 'PT08.S1(CO)', 'C6H6(GT)', 'PT08.S2(NMHC)', 'NOx(GT)', 
            'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
df = df[features]

# Drop rows with NaN
df.dropna(inplace=True)

# Scale features
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

# Create 6-hour sequences: X[i:i+6] -> y[i+6] with CO(GT) (first column) as target
seq_len = 6
X, y = [], []
for i in range(len(data_scaled) - seq_len):
    X.append(data_scaled[i:i+seq_len])
    y.append(data_scaled[i+seq_len, 0])  # CO(GT) is first column

X = np.array(X)
y = np.array(y)

# Save to ../data/data.npz
save_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'data.npz')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
np.savez(save_path, X=X, y=y, scaler=scaler)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Saved to: {os.path.abspath(save_path)}")
