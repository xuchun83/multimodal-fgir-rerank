#!/bin/bash
set -e

# This is the target directory that will be created AFTER extraction.
# The script checks for its existence to avoid re-doing work.
CUB_ROOT='resource/datasets/CUB_200_2011/'


# This whole block only runs if the final data directory does NOT exist.
if [[ ! -d "${CUB_ROOT}" ]]; then
    # Go into the datasets directory
    pushd resource/datasets
    echo "Extracting CUB_200_2011 data-set..."
    
    # --- THIS IS THE KEY CHANGE ---
    # Extract the .tgz file from inside the CUB200-2011 subfolder.
    tar -zxf CUB200-2011/CUB_200_2011.tgz
    
    # Go back to the project root
    popd
else
    echo "Dataset directory '${CUB_ROOT}' already exists. Skipping extraction."
fi


# This part runs regardless, to generate the split files.
echo "Generating the train.txt/test.txt split files"
python scripts/split_cub_for_ms_loss.py