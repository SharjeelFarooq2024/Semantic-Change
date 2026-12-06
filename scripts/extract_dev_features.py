"""Dev helper: download the pinned encoder and fill the feature cache for the dev usages."""

import time

from semchange.data.load import load_training
from semchange.features.encoder import load_encoder
from semchange.features.extract import extract_layer_means

frame = load_training("data/raw/dev/SV")
t = time.perf_counter()
encoder = load_encoder()
print(f"encoder ready on {encoder.device} in {time.perf_counter() - t:.0f}s", flush=True)
t = time.perf_counter()
out = extract_layer_means(frame, encoder, batch_size=8)
print(out.shape, f"{time.perf_counter() - t:.0f}s")
