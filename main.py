import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.stats import entropy
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score, recall_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
import os
import glob
import time
import json 
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10
sns.set_style('whitegrid')


def load_eeg_bonn(base_path='.', max_files=30):
    normal_folders = ['Z', 'O', 'N', 'F']
    anomaly_folders = ['S']
    all_data, all_labels = [], []
    
    print("Loading EEG Bonn dataset...")
    for folder in normal_folders:
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            continue
        txt_files = glob.glob(os.path.join(folder_path, '*.txt')) + glob.glob(os.path.join(folder_path, '*.TXT'))
        txt_files = txt_files[:max_files]
        print(f"  {folder}: {len(txt_files)} files")
        for file_path in txt_files:
            data = np.loadtxt(file_path)
            all_data.append(data)
            all_labels.append(np.zeros(len(data)))
    
    for folder in anomaly_folders:
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            continue
        txt_files = glob.glob(os.path.join(folder_path, '*.txt')) + glob.glob(os.path.join(folder_path, '*.TXT'))
        txt_files = txt_files[:max_files]
        print(f"  {folder}: {len(txt_files)} files")
        for file_path in txt_files:
            data = np.loadtxt(file_path)
            all_data.append(data)
            all_labels.append(np.ones(len(data)))
    
    combined_data = np.concatenate(all_data)
    combined_labels = np.concatenate(all_labels)
    print(f"  Total: {len(combined_data)} points ({np.sum(combined_labels==0)} normal, {np.sum(combined_labels==1)} anomaly)")
    return combined_data, combined_labels




def load_nab(base_path='NAB', category='realAWSCloudwatch', max_files=5):
    
    print(f"Loading NAB dataset (category: {category})...")

    data_path = os.path.join(base_path, 'data', category)
    labels_path = os.path.join(base_path, 'labels', 'combined_windows.json')

    if os.path.exists(labels_path):
        with open(labels_path, 'r') as f:
            anomaly_windows = json.load(f)
    else:
        anomaly_windows = {}

    csv_files = sorted(glob.glob(os.path.join(data_path, '*.csv')))[:max_files]
    print(f"  Found {len(csv_files)} files in {category}")

    all_data = []
    all_labels = []

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        if df.shape[1] < 2:
            continue 
        values = df.iloc[:, 1].values
        timestamps = pd.to_datetime(df.iloc[:, 0])

        labels = np.zeros(len(values), dtype=int)
        relative_path = os.path.join(category, os.path.basename(csv_file))

        if relative_path in anomaly_windows:
            for window in anomaly_windows[relative_path]:
                start_time = pd.to_datetime(window[0])
                end_time = pd.to_datetime(window[1])
                mask = (timestamps >= start_time) & (timestamps <= end_time)
                labels[mask] = 1

        all_data.append(values)
        all_labels.append(labels)
        print(f"    {os.path.basename(csv_file)}: {len(values)} points, {np.sum(labels)} anomalies")

    if len(all_data) == 0:
        print("  No data found in NAB dataset!")
        return np.array([]), np.array([])

    combined_data = np.concatenate(all_data)
    combined_labels = np.concatenate(all_labels)
    print(f"  Total: {len(combined_data)} points ({np.sum(combined_labels==0)} normal, {np.sum(combined_labels==1)} anomaly)")

    return combined_data, combined_labels


def load_mitbih_ecg(base_path='mit-bih-svdb'):
    print("Loading MIT-BIH ECG dataset...")
    import wfdb
    records = ['800', '801', '802', '803', '804']
    all_signals = []
    all_labels = []
    
    for record in records:
        record_path = os.path.join(base_path, record)
        signals, fields = wfdb.rdsamp(record_path)
        annotations = wfdb.rdann(record_path, 'atr')
        
        signal_data = signals[:, 0]
        labels = np.zeros(len(signal_data))
        
        for ann_sample, ann_type in zip(annotations.sample, annotations.symbol):
            if ann_type in ['V', 'F', 'E']:
                start = max(0, ann_sample - 50)
                end = min(len(labels), ann_sample + 50)
                labels[start:end] = 1
        
        all_signals.append(signal_data)
        all_labels.append(labels)
    
    data = np.concatenate(all_signals)
    labels = np.concatenate(all_labels)
    print(f"  Total: {len(data)} points ({np.sum(labels==0)} normal, {np.sum(labels==1)} anomaly)")
    return data, labels


def create_sliding_windows(data, window_size, overlap):
    step = int(window_size * (1 - overlap))
    windows, indices = [], []
    for i in range(0, len(data) - window_size + 1, step):
        windows.append(data[i:i + window_size])
        indices.append(i)
    return np.array(windows), np.array(indices)


def extract_features(window):
    features = [
        np.mean(window),
        np.std(window),
        np.min(window),
        np.max(window),
        np.max(window) - np.min(window)
    ]
    
    fft_vals = np.abs(np.fft.rfft(window))
    
    num_bands = 5
    bands = np.array_split(fft_vals, num_bands)
    
    for band in bands:
        if len(band) > 0:
            features.append(np.sum(band**2))
        else:
            features.append(0)
            
    features.append(np.sum(fft_vals**2))
    
    if np.sum(fft_vals) > 0:
        frequencies = np.fft.rfftfreq(len(window))
        spectral_centroid = np.sum(frequencies * fft_vals) / np.sum(fft_vals)
        features.append(spectral_centroid)
    else:
        features.append(0)
    
    hist, _ = np.histogram(window, bins=10, density=True)
    features.append(entropy(hist + 1e-10))
    
    features.append(np.sum(np.diff(np.sign(window)) != 0))
    
    return np.array(features)


def extract_all_features(windows):
    return np.array([extract_features(w) for w in windows])


class Conv1DAE(nn.Module):
    def __init__(self, input_length, latent_dim=16):
        super(Conv1DAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=7, stride=2, padding=3, output_padding=1),
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=16):
        super(LSTMAE, self).__init__()
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, input_dim, batch_first=True)
    
    def forward(self, x):
        _, (hidden, _) = self.encoder_lstm(x)
        latent = self.encoder_fc(hidden[-1])
        decoded_hidden = self.decoder_fc(latent).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder_lstm(decoded_hidden)
        return decoded


class TimeSeriesDataset(Dataset):
    def __init__(self, windows):
        self.windows = torch.FloatTensor(windows)
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        return self.windows[idx]


def train_autoencoder(model, train_loader, epochs=25, lr=0.001, model_name="AE"):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    start = time.time()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            if isinstance(model, Conv1DAE):
                batch = batch.unsqueeze(1)
            else:
                batch = batch.unsqueeze(-1)
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f'  [{model_name}] Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Time: {time.time()-start:.1f}s')
    
    return model


def compute_reconstruction_errors(model, windows, batch_size=256):
    model.eval()
    errors = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i:min(i+batch_size, len(windows))]
            batch_tensor = torch.FloatTensor(batch)
            if isinstance(model, Conv1DAE):
                batch_tensor = batch_tensor.unsqueeze(1)
            else:
                batch_tensor = batch_tensor.unsqueeze(-1)
            output = model(batch_tensor)
            batch_errors = torch.mean((output - batch_tensor) ** 2, dim=[1, 2]).numpy()
            errors.extend(batch_errors)
    return np.array(errors)


def compute_metrics(y_true, y_pred, y_scores):
    if len(np.unique(y_true)) < 2:
        return {'PR-AUC': 0.0, 'F1': 0.0, 'Recall': 0.0, 'Precision': 0.0, 'Latency': -1}
    
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    f1 = f1_score(y_true, y_pred)
    recall_out = recall_score(y_true, y_pred)
    if np.sum(y_pred) > 0:
        precision_out = np.sum((y_pred == 1) & (y_true == 1)) / np.sum(y_pred)
    else:
        precision_out = 0.0
    
    latencies = []
    
    diff = np.diff(np.concatenate(([0], y_true, [0])))
    anomaly_starts = np.where(diff == 1)[0]
    anomaly_ends = np.where(diff == -1)[0]
    
    for start, end in zip(anomaly_starts, anomaly_ends):
        segment_pred = y_pred[start:end]
        
        detection_indices = np.where(segment_pred == 1)[0]
        
        if len(detection_indices) > 0:
            first_detection_in_segment = detection_indices[0]
            latencies.append(first_detection_in_segment)
        else:
            pass
            
    if len(latencies) > 0:
        avg_latency = np.mean(latencies)
    else:
        avg_latency = -1 
    
    return {
        'PR-AUC': pr_auc, 
        'F1': f1, 
        'Recall': recall_out, 
        'Precision': precision_out, 
        'Latency': avg_latency
    }


def visualize_anomalies(data, window_indices, anomaly_scores, true_labels, title, window_size):
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    plot_len = min(5000, len(data))
    
    axes[0].plot(data[:plot_len], alpha=0.7, linewidth=0.8, color='steelblue')
    axes[0].set_title(f'{title} - Original Signal', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Time (samples)', fontsize=10)
    axes[0].set_ylabel('Amplitude', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    anomaly_map = np.zeros(len(data))
    for idx, score in zip(window_indices, anomaly_scores):
        if idx < len(data):
            anomaly_map[idx:min(idx+window_size, len(data))] = max(anomaly_map[idx:min(idx+window_size, len(data))].max(), score)
    norm_scores = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min() + 1e-10)
    
    im = axes[1].imshow(norm_scores[:plot_len].reshape(1, -1), aspect='auto', cmap='hot', extent=[0, plot_len, 0, 1])
    axes[1].set_title('Anomaly Heatmap (Red = High Anomaly Score)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Time (samples)', fontsize=10)
    axes[1].set_yticks([])
    cbar = plt.colorbar(im, ax=axes[1])
    cbar.set_label('Anomaly Score', fontsize=10)
    
    if true_labels is not None and len(true_labels) == len(data):
        anomaly_idx = np.where(true_labels == 1)[0]
        axes[2].plot(data[:plot_len], alpha=0.7, linewidth=0.8, color='steelblue')
        anomaly_subset = anomaly_idx[anomaly_idx < plot_len]
        if len(anomaly_subset) > 0:
            axes[2].scatter(anomaly_subset, data[anomaly_subset], color='red', s=3, alpha=0.6, label='True Anomalies')
        axes[2].set_title('Ground Truth Anomalies', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Time (samples)', fontsize=10)
        axes[2].set_ylabel('Amplitude', fontsize=10)
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}_viz.png', dpi=120, bbox_inches='tight')
    plt.close()


def visualize_reconstruction(windows, model, num_samples=3, title="Reconstruction"):
    model.eval()
    indices = np.random.choice(len(windows), min(num_samples, len(windows)), replace=False)
    
    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 4 * len(indices)))
    if len(indices) == 1: axes = [axes] 
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            window = windows[idx]
            
            window_tensor = torch.FloatTensor(window).unsqueeze(0)
            if isinstance(model, Conv1DAE):
                window_tensor = window_tensor.unsqueeze(1) 
                recon = model(window_tensor).squeeze().numpy()
            else:
                window_tensor = window_tensor.unsqueeze(-1) 
                recon = model(window_tensor).squeeze().numpy()
            
            mse = np.mean((window - recon)**2)
            
            axes[i].plot(window, label='Oryginał (Wejście)', color='black', alpha=0.7, linewidth=1.5)
            axes[i].plot(recon, label='Rekonstrukcja (Wyjście)', color='#FF5733', linestyle='--', linewidth=2)
            
            axes[i].set_title(f'Okno nr {idx} | Błąd rekonstrukcji (MSE): {mse:.5f}', fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            
            axes[i].legend(loc='upper right', frameon=True, framealpha=0.9)

    plt.tight_layout()
    filename = f'{title.replace(" ", "_")}_recon.png'
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  -> Zapisano wizualizację: {filename}")


def run_experiment(data, labels, name, window_size=256, overlap=0.5, latent_dim=16, epochs=25, use_lstm=True, visualize=True):
    print(f"\n{'='*70}")
    print(f"Dataset: {name} | WS={window_size}, Overlap={overlap}, Latent={latent_dim}")
    print(f"{'='*70}")
    
    start = time.time()
    
    windows, window_idx = create_sliding_windows(data, window_size, overlap)

    window_labels = []
    for idx in window_idx:
        if labels is not None and len(labels) > idx:
            window_labels.append(np.max(labels[idx:min(idx+window_size, len(labels))]))
        else:
            window_labels.append(0)
    window_labels = np.array(window_labels)

    print(f"Windows: {len(windows)} (Normal: {np.sum(window_labels==0)}, Anomaly: {np.sum(window_labels==1)})")

    scaler_ae = MinMaxScaler()
    orig_shape = windows.shape
    
    normal_indices = np.where(window_labels == 0)[0]
    
    if len(normal_indices) > 0:
        scaler_ae.fit(windows[normal_indices].reshape(-1, 1))
    else:
        # Fallback
        scaler_ae.fit(windows.reshape(-1, 1))
        
    windows = scaler_ae.transform(windows.reshape(-1, 1)).reshape(orig_shape)
    
    normal_windows = windows[window_labels == 0]
    if len(normal_windows) == 0:
        print("Error: Brak normalnych okien do treningu")
        return None
    
    features = extract_all_features(windows)
    scaler_feat = StandardScaler()
    
    if len(normal_indices) > 0:
        scaler_feat.fit(features[normal_indices])
    else:
        scaler_feat.fit(features)
        
    features_scaled = scaler_feat.transform(features)
    
    print("\nClassical Methods:")
    iso = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    iso.fit(features_scaled[window_labels == 0])
    iso_scores = -iso.score_samples(features_scaled)
    iso_threshold = np.percentile(iso_scores[window_labels == 0], 90)
    iso_pred = (iso_scores > iso_threshold).astype(int)
    iso_metrics = compute_metrics(window_labels, iso_pred, iso_scores)
    print(f"  IF:  F1={iso_metrics['F1']:.4f}, PR-AUC={iso_metrics['PR-AUC']:.4f}")
    
    lof = LocalOutlierFactor(contamination=0.1, novelty=True, n_neighbors=20)
    lof.fit(features_scaled[window_labels == 0])
    lof_scores = -lof.score_samples(features_scaled)
    lof_threshold = np.percentile(lof_scores[window_labels == 0], 90)
    lof_pred = (lof_scores > lof_threshold).astype(int)
    lof_metrics = compute_metrics(window_labels, lof_pred, lof_scores)
    print(f"  LOF: F1={lof_metrics['F1']:.4f}, PR-AUC={lof_metrics['PR-AUC']:.4f}")
    
    print("\nAutoencoder Methods:")
    train_dataset = TimeSeriesDataset(normal_windows)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    
    conv_ae = Conv1DAE(window_size, latent_dim)
    conv_ae = train_autoencoder(conv_ae, train_loader, epochs, model_name="Conv-AE")
    conv_errors = compute_reconstruction_errors(conv_ae, windows)
    
    normal_conv_errors = conv_errors[window_labels == 0]
    conv_threshold = np.mean(normal_conv_errors) + 3 * np.std(normal_conv_errors)
    
    conv_pred = (conv_errors > conv_threshold).astype(int)
    conv_metrics = compute_metrics(window_labels, conv_pred, conv_errors)

    print(f"  Conv-AE: F1={conv_metrics['F1']:.4f}, PR-AUC={conv_metrics['PR-AUC']:.4f}")
    
    lstm_metrics = None
    if use_lstm:
        lstm_ae = LSTMAE(input_dim=1, hidden_dim=32, latent_dim=latent_dim)
        lstm_ae = train_autoencoder(lstm_ae, train_loader, epochs, model_name="LSTM-AE")
        lstm_errors = compute_reconstruction_errors(lstm_ae, windows)
        
        normal_lstm_errors = lstm_errors[window_labels == 0]
        lstm_threshold = np.mean(normal_lstm_errors) + 3 * np.std(normal_lstm_errors)
        
        lstm_pred = (lstm_errors > lstm_threshold).astype(int)
        lstm_metrics = compute_metrics(window_labels, lstm_pred, lstm_errors)

        print(f"  LSTM-AE: F1={lstm_metrics['F1']:.4f}, PR-AUC={lstm_metrics['PR-AUC']:.4f}")
    
    if visualize:
        visualize_anomalies(data, window_idx, conv_errors, labels, f'{name}_Conv-AE', window_size)
        visualize_reconstruction(windows, conv_ae, 3, f'{name}_Conv-AE')
        if use_lstm and lstm_metrics:
            visualize_reconstruction(windows, lstm_ae, 3, f'{name}_LSTM-AE')
    
    print(f"\n✓ Completed in {time.time()-start:.1f}s")
    
    results = {
        'dataset': name, 'window_size': window_size, 'overlap': overlap, 'latent_dim': latent_dim,
        'Isolation Forest': iso_metrics, 'LOF': lof_metrics, '1D-Conv AE': conv_metrics
    }
    if lstm_metrics:
        results['LSTM AE'] = lstm_metrics
    return results

def analyze_parameters(data, labels, name):
    print(f"\n{'='*70}")
    print(f"Parameter Analysis: {name}")
    print(f"{'='*70}")
    
    results = []
    
    print("\nTesting ONE parameter value per type for faster analysis:")
    
    print("  Window Size: 512")
    r = run_experiment(data, labels, f"{name}_WS512", 512, 0.5, 16, 10, False, False)
    if r:
        results.append(r)
    
    print("\n  Overlap: 0.75")
    r = run_experiment(data, labels, f"{name}_OV0.75", 256, 0.75, 16, 10, False, False)
    if r:
        results.append(r)
    
    print("\n  Latent Dimension: 32")
    r = run_experiment(data, labels, f"{name}_LD32", 256, 0.5, 32, 10, False, False)
    if r:
        results.append(r)
    
    return results


def create_results_table(all_results):
    rows = []
    for r in all_results:
        if r is None:
            continue
        methods = ['Isolation Forest', 'LOF', '1D-Conv AE']
        if 'LSTM AE' in r:
            methods.append('LSTM AE')
        for m in methods:
            if m in r:
                rows.append({
                    'Dataset': r['dataset'], 'Window_Size': r['window_size'], 'Overlap': r['overlap'],
                    'Latent_Dim': r['latent_dim'], 'Method': m,
                    'PR-AUC': r[m]['PR-AUC'], 'F1': r[m]['F1'], 'Recall': r[m]['Recall'],
                    'Precision': r[m]['Precision'], 'Latency': r[m]['Latency']
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    total_start = time.time()
    all_results = []
    
    print("\n" + "="*70)
    print(" "*15 + "ANOMALY DETECTION IN TIME SERIES")
    print("="*70)
    
    print("\n" + "="*70)
    print("EXPERIMENT 1: EEG Bonn Dataset")
    print("="*70)
    eeg_data, eeg_labels = load_eeg_bonn('.', 30)
    r1 = run_experiment(eeg_data, eeg_labels, "EEG_Bonn", 256, 0.5, 16, 25, True, True)
    if r1:
        all_results.append(r1)
    
    
    print("\n" + "="*70)
    print("EXPERIMENT 2: NAB Dataset")
    print("="*70)
    nab_data, nab_labels = load_nab(base_path='NAB', category='realAWSCloudwatch', max_files=5)
    
    if len(nab_data) > 0:
        r2 = run_experiment(nab_data, nab_labels, "NAB_realAWSCloudwatch", 64, 0.75, 16, 25, True, True)
        if r2:
            all_results.append(r2)
    else:
        print("  NAB dataset is empty. Skipping experiment.")

    
    print("\n" + "="*70)
    print("EXPERIMENT 3: MIT-BIH ECG Dataset")
    print("="*70)
    ecg_data, ecg_labels = load_mitbih_ecg('mit-bih-svdb')
    r3 = run_experiment(ecg_data, ecg_labels, "MIT-BIH_ECG", 256, 0.5, 16, 25, False, True)
    if r3:
        all_results.append(r3)
    
    print("\n" + "="*70)
    print("PARAMETER ANALYSIS (comment out to skip, saves ~5-6 minutes)")
    print("="*70)
    
    all_results.extend([r for r in analyze_parameters(eeg_data, eeg_labels, "EEG_Params") if r])
    all_results.extend([r for r in analyze_parameters(nab_data, nab_labels, "NAB_Params") if r])
    all_results.extend([r for r in analyze_parameters(ecg_data, ecg_labels, "ECG_Params") if r])
    
    if len(all_results) > 0:
        print("\n" + "="*70)
        print("GENERATING REPORT")
        print("="*70)
        
        df = create_results_table(all_results)
        print("\n" + df.to_string(index=False))
        df.to_csv('anomaly_detection_results.csv', index=False)
        print("\n✓ Saved: anomaly_detection_results.csv")
        
        print("\n" + "="*70)
        print("CREATING PLOTS")
        print("="*70)
        
        main_res = df[df['Dataset'].isin(['EEG_Bonn', 'NAB', 'MIT-BIH_ECG'])]
        
        if len(main_res) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            
            datasets = main_res['Dataset'].unique()
            methods = main_res['Method'].unique()
            metrics_plot = ['PR-AUC', 'F1', 'Recall']
            
            for idx, metric in enumerate(metrics_plot):
                ax = axes[idx // 2, idx % 2]
                x_pos = np.arange(len(datasets))
                width = 0.8 / len(methods)
                
                for i, method in enumerate(methods):
                    vals = []
                    for dataset in datasets:
                        data_method = main_res[(main_res['Dataset'] == dataset) & (main_res['Method'] == method)]
                        vals.append(data_method[metric].values[0] if len(data_method) > 0 else 0)
                    ax.bar(x_pos + i * width, vals, width, label=method, alpha=0.85)
                
                ax.set_title(f'{metric} Comparison Across Datasets', fontweight='bold', fontsize=13)
                ax.set_xlabel('Dataset', fontsize=11)
                ax.set_ylabel(metric, fontsize=11)
                ax.set_xticks(x_pos + width * (len(methods) - 1) / 2)
                ax.set_xticklabels(datasets, rotation=20, ha='right', fontsize=10)
                ax.legend(fontsize=9, loc='lower right')
                ax.grid(True, alpha=0.3, axis='y')
                ax.set_ylim([0, 1.05])
            
            axes[1, 1].text(0.5, 0.5, 'Classical Methods\nvs\nDeep Learning Autoencoders', 
                           ha='center', va='center', fontsize=15, fontweight='bold',
                           transform=axes[1, 1].transAxes)
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            plt.savefig('metrics_comparison.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("✓ Saved: metrics_comparison.png")
        
        param_res = df[df['Dataset'].str.contains('Params')]
        
        if len(param_res) > 0:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            ws_res = param_res[param_res['Dataset'].str.contains('_WS')]
            if len(ws_res) > 0:
                baseline = main_res[main_res['Window_Size'] == 256].groupby('Method')['F1'].mean()
                for method in ws_res['Method'].unique():
                    m_data = ws_res[ws_res['Method'] == method]
                    if len(m_data) > 0:
                        ws_values = [256, 512]
                        f1_values = [baseline.get(method, 0), m_data['F1'].values[0]]
                        axes[0].plot(ws_values, f1_values, marker='o', 
                                   label=method, linewidth=2.5, markersize=9)
                axes[0].set_title('Window Size Impact on F1 Score', fontweight='bold', fontsize=13)
                axes[0].set_xlabel('Window Size (samples)', fontsize=11)
                axes[0].set_ylabel('F1 Score', fontsize=11)
                axes[0].legend(fontsize=10)
                axes[0].grid(True, alpha=0.3)
                axes[0].set_ylim([0, 1])
            else:
                axes[0].text(0.5, 0.5, 'No data', ha='center', va='center', transform=axes[0].transAxes)
                axes[0].axis('off')
            
            ov_res = param_res[param_res['Dataset'].str.contains('_OV')]
            if len(ov_res) > 0:
                baseline = main_res[main_res['Overlap'] == 0.5].groupby('Method')['F1'].mean()
                for method in ov_res['Method'].unique():
                    m_data = ov_res[ov_res['Method'] == method]
                    if len(m_data) > 0:
                        ov_values = [0.5, 0.75]
                        f1_values = [baseline.get(method, 0), m_data['F1'].values[0]]
                        axes[1].plot(ov_values, f1_values, marker='s', 
                                   label=method, linewidth=2.5, markersize=9)
                axes[1].set_title('Overlap Impact on F1 Score', fontweight='bold', fontsize=13)
                axes[1].set_xlabel('Overlap Ratio', fontsize=11)
                axes[1].set_ylabel('F1 Score', fontsize=11)
                axes[1].legend(fontsize=10)
                axes[1].grid(True, alpha=0.3)
                axes[1].set_ylim([0, 1])
            else:
                axes[1].text(0.5, 0.5, 'No data', ha='center', va='center', transform=axes[1].transAxes)
                axes[1].axis('off')
            
            ld_res = param_res[param_res['Dataset'].str.contains('_LD')]
            if len(ld_res) > 0:
                baseline = main_res[main_res['Latent_Dim'] == 16].groupby('Method')['F1'].mean()
                for method in ld_res['Method'].unique():
                    m_data = ld_res[ld_res['Method'] == method]
                    if len(m_data) > 0:
                        ld_values = [16, 32]
                        f1_values = [baseline.get(method, 0), m_data['F1'].values[0]]
                        axes[2].plot(ld_values, f1_values, marker='^', 
                                   label=method, linewidth=2.5, markersize=9)
                axes[2].set_title('Latent Dimension Impact on F1 Score', fontweight='bold', fontsize=13)
                axes[2].set_xlabel('Latent Dimension', fontsize=11)
                axes[2].set_ylabel('F1 Score', fontsize=11)
                axes[2].legend(fontsize=10)
                axes[2].grid(True, alpha=0.3)
                axes[2].set_ylim([0, 1])
            else:
                axes[2].text(0.5, 0.5, 'No data', ha='center', va='center', transform=axes[2].transAxes)
                axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig('parameter_analysis.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("✓ Saved: parameter_analysis.png")
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        
        summary = df[df['Dataset'].isin(['EEG_Bonn', 'NAB', 'MIT-BIH_ECG'])]
        if len(summary) > 0:
            print("\n📊 Best Methods per Dataset:\n")
            for dataset in ['EEG_Bonn', 'NAB', 'MIT-BIH_ECG']:
                ds_res = summary[summary['Dataset'] == dataset]
                if len(ds_res) > 0:
                    best = ds_res.loc[ds_res['F1'].idxmax()]
                    print(f"  {dataset}:")
                    print(f"    Best Method: {best['Method']}")
                    print(f"    F1:          {best['F1']:.4f}")
                    print(f"    PR-AUC:      {best['PR-AUC']:.4f}")
                    print(f"    Recall:      {best['Recall']:.4f}")
                    print(f"    Precision:   {best['Precision']:.4f}\n")
            
            print("="*70)
            print("AVERAGE PERFORMANCE BY METHOD")
            print("="*70)
            avg = summary.groupby('Method')[['F1', 'PR-AUC', 'Recall', 'Precision']].mean()
            print("\n" + avg.to_string())
        
        if len(param_res) > 0:
            print("\n" + "="*70)
            print("PARAMETER INSIGHTS")
            print("="*70)
            
            baseline_f1 = main_res.groupby('Method')['F1'].mean()
            
            ws_res = param_res[param_res['Dataset'].str.contains('_WS')]
            if len(ws_res) > 0:
                ws_f1 = ws_res.groupby('Method')['F1'].mean()
                print(f"\n📏 Window Size 512 vs 256 (baseline):")
                for method in ws_f1.index:
                    change = ws_f1[method] - baseline_f1.get(method, 0)
                    direction = "↑" if change > 0 else "↓"
                    print(f"  {method}: {direction} {abs(change):.4f} (512: {ws_f1[method]:.4f}, 256: {baseline_f1.get(method, 0):.4f})")
            
            ov_res = param_res[param_res['Dataset'].str.contains('_OV')]
            if len(ov_res) > 0:
                ov_f1 = ov_res.groupby('Method')['F1'].mean()
                print(f"\n🔄 Overlap 0.75 vs 0.5 (baseline):")
                for method in ov_f1.index:
                    change = ov_f1[method] - baseline_f1.get(method, 0)
                    direction = "↑" if change > 0 else "↓"
                    print(f"  {method}: {direction} {abs(change):.4f} (0.75: {ov_f1[method]:.4f}, 0.5: {baseline_f1.get(method, 0):.4f})")
            
            ld_res = param_res[param_res['Dataset'].str.contains('_LD')]
            if len(ld_res) > 0:
                ld_f1 = ld_res.groupby('Method')['F1'].mean()
                print(f"\n🧠 Latent Dimension 32 vs 16 (baseline):")
                for method in ld_f1.index:
                    if method in baseline_f1.index:
                        change = ld_f1[method] - baseline_f1[method]
                        direction = "↑" if change > 0 else "↓"
                        print(f"  {method}: {direction} {abs(change):.4f} (32: {ld_f1[method]:.4f}, 16: {baseline_f1[method]:.4f})")
        
        total_time = time.time() - total_start
        print("\n" + "="*70)
        print("COMPLETED! 🎉")
        print("="*70)
        print(f"\n📈 Statistics:")
        print(f"  Total experiments:  {len(all_results)}")
        print(f"  Execution time:     {total_time/60:.2f} minutes")
        print(f"  Average per exp:    {total_time/len(all_results):.1f} seconds")
        
        print(f"\n📁 Generated Files:")
        print(f"  → anomaly_detection_results.csv")
        print(f"  → metrics_comparison.png")
        print(f"  → parameter_analysis.png")
        viz_files = [f for f in os.listdir('.') if f.endswith('_viz.png') or f.endswith('_recon.png')]
        print(f"  → {len(viz_files)} visualization files")
        print("\n" + "="*70 + "\n")