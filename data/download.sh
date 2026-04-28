#!/bin/bash
# Download script for Titanic dataset
# This script downloads the Titanic dataset from a public source

echo "Downloading Titanic dataset..."
echo "======================================"

# Check if wget or curl is available
if ! command -v wget &> /dev/null && ! command -v curl &> /dev/null; then
    echo "Error: wget or curl is required to download data."
    echo "Install with: sudo apt-get install wget"
    exit 1
fi

# Dataset URL (public source)
DATASET_URL="https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

echo "Downloading from: $DATASET_URL"

if command -v wget &> /dev/null; then
    wget "$DATASET_URL" -O train.csv
elif command -v curl &> /dev/null; then
    curl "$DATASET_URL" -o train.csv
fi

if [ $? -eq 0 ]; then
    echo "✓ Download successful: train.csv"
    echo "Number of lines: $(wc -l < train.csv)"
else
    echo "✗ Download failed"
    exit 1
fi

echo "======================================"
echo "Dataset ready for use!"
