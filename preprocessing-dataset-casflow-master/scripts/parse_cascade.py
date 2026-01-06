import pandas as pd
import matplotlib.pyplot as plt

def parse_cascade_line(line):
    """
    Parse satu baris cascade menjadi daftar timestamp.
    Format baris: event_id \t node:time \t node,node:time ...
    """
    parts = line.strip().split('\t')
    if len(parts) < 2:
        return []
    timestamps = []
    for entry in parts[1:]:
        try:
            ts = int(entry.split(':')[-1])  # ambil angka setelah ':'
            timestamps.append(ts)
        except ValueError:
            continue
    return timestamps

def build_cumulative_series(file_path, interval=1):
    """
    Membaca file cascade dan membangun deret waktu kumulatif C(t).
    - file_path: path ke file txt (train.txt, val.txt, test.txt)
    - interval: unit waktu untuk agregasi (default 1 = gunakan raw timestamp)
    """
    all_timestamps = []
    with open(file_path, 'r') as f:
        for line in f:
            ts_list = parse_cascade_line(line)
            all_timestamps.extend(ts_list)

    # Buat DataFrame
    df = pd.DataFrame({'timestamp': all_timestamps})
    # Normalisasi ke interval (misalnya per 100 atau per 3600 untuk jam)
    df['t'] = df['timestamp'] // interval
    # Hitung kumulatif
    ts_count = df.groupby('t').size().cumsum().reset_index(name='C')
    return ts_count

# === Contoh penggunaan ===
# Ganti dengan path file kamu
train_series = build_cumulative_series("../Data/train.txt", interval=100)  # interval 100 misalnya
val_series   = build_cumulative_series("../Data/val.txt", interval=100)
test_series  = build_cumulative_series("../Data/test.txt", interval=100)

# Gabungkan semua
all_series = pd.concat([train_series, val_series, test_series]).sort_values('t')
all_series = all_series.groupby('t').sum().cumsum().reset_index()

# Plot hasil
plt.figure(figsize=(8,5))
plt.plot(all_series['t'], all_series['C'], 'b.-')
plt.xlabel("Time (normalized)")
plt.ylabel("C(t) - cumulative count")
plt.title("Cumulative diffusion curve C(t)")
plt.grid(True)
plt.show()

# Simpan ke CSV
all_series.to_csv("../data/cumulative_Ct.csv", index=False)
print("Deret waktu kumulatif disimpan ke cumulative_Ct.csv")
