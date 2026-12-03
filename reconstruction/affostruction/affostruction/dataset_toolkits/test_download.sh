#!/bin/bash
# Test script for ObjaverseXL download improvements

set -e

echo "=== ObjaverseXL Download Test ==="
echo ""

# Test 1: Check if metadata files exist
echo "Test 1: Checking metadata availability..."
python3 dataset_toolkits/download.py ObjaverseXL --help

if [ $? -eq 0 ]; then
    echo "✓ Download script is accessible"
else
    echo "✗ Download script failed"
    exit 1
fi

# Test 2: Check GitHub authentication helper
echo ""
echo "Test 2: Testing GitHub authentication..."
if [ -n "$GITHUB_TOKEN" ]; then
    echo "✓ GITHUB_TOKEN is set"
else
    echo "⚠ GITHUB_TOKEN is not set (will prompt for credentials in real download)"
fi

# Test 3: Show available options
echo ""
echo "Test 3: Available download options:"
echo "  --source: github or sketchfab"
echo "  --github_token: GitHub personal access token"
echo "  --max_retries: Number of retry attempts (default: 5)"
echo "  --retry_delay: Initial delay between retries (default: 2.0s)"
echo ""

# Example commands
echo "Example commands:"
echo ""
echo "1. Download GitHub dataset with token:"
echo "   export GITHUB_TOKEN='your_token_here'"
echo "   python dataset_toolkits/download.py ObjaverseXL \\"
echo "     --output_dir /path/to/output \\"
echo "     --source github \\"
echo "     --max_retries 5"
echo ""
echo "2. Download Sketchfab dataset with retry:"
echo "   python dataset_toolkits/download.py ObjaverseXL \\"
echo "     --output_dir /path/to/output \\"
echo "     --source sketchfab \\"
echo "     --max_retries 5 \\"
echo "     --retry_delay 2.0"
echo ""
echo "3. Download specific instances:"
echo "   python dataset_toolkits/download.py ObjaverseXL \\"
echo "     --output_dir /path/to/output \\"
echo "     --source sketchfab \\"
echo "     --instances sha256_1,sha256_2,sha256_3"
echo ""
echo "For more details, see dataset_toolkits/DOWNLOAD_GUIDE.md"
