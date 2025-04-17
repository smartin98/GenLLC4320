import zarr
import os

# Instead of DirectoryStore, use plain path with open_group
store_path = 'input_data/val_agulhas_fixed.zarr'

# This tells zarr to treat it as a V2 store
root = zarr.open_group(store_path, mode='a')

# Define dimension mappings
dims_map = {
    "Theta": ["patch", "time", "j", "i"],
    "Salt": ["patch", "time", "j", "i"],
    "Eta": ["patch", "time", "j", "i"],
    "Eta_subinertial": ["patch","time", "j", "i"],
    "U_subinertial": ["patch","time", "j", "i"],
    "V_subinertial": ["patch","time", "j", "i"],
    "oceTAUX": ["patch","time", "j", "i"],
    "oceTAUY": ["patch","time", "j", "i"],
    "i": ["i"],
    "j": ["j"],
    "patch_i": ["patch", "i"],
    "patch_j": ["patch", "j"],
    "patch_time": ["patch","time"],
}

# Inject missing metadata
for var, dims in dims_map.items():
    if var in root.array_keys():
        print(f"Fixing metadata for: {var}")
        arr = root[var]
        arr.attrs["_ARRAY_DIMENSIONS"] = dims

# Consolidate metadata
from zarr.convenience import consolidate_metadata
consolidate_metadata(root.store)

print("Metadata patch complete.")

