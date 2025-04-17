import zarr
import os
import numpy as np
from tqdm import tqdm

# Open the source dataset
source = zarr.open('input_data/val_agulhas.zarr', mode='r')

# Create a new target dataset
target = zarr.open('input_data/val_agulhas_fixed.zarr', mode='w',zarr_version=2)

# Variables that need trimming (those with 82825 in first dimension)
need_trimming = [] #['Theta', 'U_subinertial', 'oceTAUY']

keys = ['Eta','Eta_subinertial','Theta','Salt','U_subinertial','V_subinertial','oceTAUX','oceTAUY','patch_i','patch_j','patch_time']



# Process each variable
for key in tqdm(keys):
    print('Fixing variable: ' + key)
    array = source[key]
    
    # For scalar arrays (shape=())
    if array.shape == ():
        # Create the array first, then assign value
        ds = target.create_array(name=key, shape=(), dtype=array.dtype)
        ds[()] = array[()]
        continue
    
    # Determine shape and chunks
    shape = array.shape
    chunks = array.chunks
    new_chunks = list(chunks)
    
    # Check if it's one of the arrays that needs dimension adjustment
    if key in need_trimming and shape[0] == 15675+1:
        # Trim the first dimension to 82824
        new_shape = (15675,) + shape[1:]
        
        # Set optimized chunks
        if len(shape) == 4:  # 4D arrays like (82825, 10, 256, 256)
            new_chunks = (6, 10, 256, 256)
        elif len(shape) == 2 and chunks[0] == 12:
            new_chunks = (6, chunks[1])
        
        # Create array
        ds = target.create_array(
            name=key, 
            shape=new_shape, 
            chunks=tuple(new_chunks), 
            dtype=array.dtype
        )
        
        # Copy data in chunks to avoid memory issues
        chunk_size = 1000
        for i in range(0, 15675, chunk_size):
            end_idx = min(i + chunk_size, 15675)
            ds[i:end_idx] = array[i:end_idx]
    
    # Handle the large arrays that need chunk optimization but no trimming
    elif len(shape) >= 2 and shape[0] == 15675:
        # Optimize chunks
        if len(shape) == 4:  # 4D arrays
            new_chunks = (6, 10, 256, 256)
        elif len(shape) == 2 and chunks[0] == 12:
            new_chunks = (6, chunks[1])
        
        # Create array
        ds = target.create_array(
            name=key, 
            shape=shape, 
            chunks=tuple(new_chunks), 
            dtype=array.dtype
        )
        
        # Copy data in chunks
        chunk_size = 1000
        for i in range(0, shape[0], chunk_size):
            end_idx = min(i + chunk_size, shape[0])
            ds[i:end_idx] = array[i:end_idx]
    
    # For smaller arrays, create and fill directly
    else:
        ds = target.create_array(
            name=key, 
            shape=shape, 
            chunks=chunks, 
            dtype=array.dtype
        )
        ds[:] = array[:]

print("Conversion complete!")

print('Fixing metadata')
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


