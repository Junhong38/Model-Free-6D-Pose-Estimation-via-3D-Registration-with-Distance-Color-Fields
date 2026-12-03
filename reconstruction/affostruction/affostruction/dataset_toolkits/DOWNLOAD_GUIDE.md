# ObjaverseXL Download Guide

This guide explains how to download ObjaverseXL datasets (GitHub and Sketchfab) with robust error handling and authentication.

## Common Issues and Solutions

### Issue 1: GitHub Authentication Prompts

**Problem:** When downloading from GitHub, you see:

```
Username for 'https://github.com':
```

**Solution:** Provide a GitHub Personal Access Token

#### Create GitHub Token:

1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Select scopes: `repo` (for private repos) or `public_repo` (for public repos only)
4. Copy the generated token

#### Use the token:

**Option A: Environment variable (recommended)**

```bash
export GITHUB_TOKEN="your_token_here"
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /path/to/output \
  --source github
```

**Option B: Command line argument**

```bash
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /path/to/output \
  --source github \
  --github_token "your_token_here"
```

### Issue 2: Sketchfab Incomplete Downloads

**Problem:** Downloads fail with:

```
http.client.IncompleteRead: IncompleteRead(21229879 bytes read, 46330005 more expected)
```

**Solution:** The download script now includes automatic retry with exponential backoff.

#### Configuration:

```bash
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /path/to/output \
  --source sketchfab \
  --max_retries 5 \
  --retry_delay 2.0
```

- `--max_retries`: Number of retry attempts (default: 5)
- `--retry_delay`: Initial delay between retries in seconds (default: 2.0)
  - Uses exponential backoff: 2s, 4s, 8s, 16s, 32s...

## Features

### 1. Batch Processing

Downloads are processed in batches of 10 objects. If a batch fails, only that batch is retried (not the entire dataset).

### 2. Automatic Retry

- Network errors (IncompleteRead, Connection, Timeout) trigger automatic retry
- Exponential backoff prevents overwhelming the server
- Non-retryable errors fail immediately

### 3. Progress Tracking

Detailed progress output shows:

- Batch completion status
- Retry attempts with wait times
- Final summary of successes/failures

### 4. HTTP Read Patching

The script monkey-patches `http.client.HTTPResponse.read` to handle incomplete reads at the lowest level, improving overall reliability.

## Complete Examples

### Download GitHub Dataset

```bash
# Set token
export GITHUB_TOKEN="ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# Download
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_github \
  --source github \
  --max_retries 5 \
  --retry_delay 2.0
```

### Download Sketchfab Dataset

```bash
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --max_retries 5 \
  --retry_delay 2.0
```

### Download with Filtering

```bash
# Only high-quality objects (aesthetic score >= 5.0)
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --filter_low_aesthetic_score 5.0
```

### Download Specific Instances

```bash
# From a file
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --instances /path/to/sha256_list.txt

# Or comma-separated
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --instances "sha256_1,sha256_2,sha256_3"
```

### Parallel Downloads (Multiple Workers)

```bash
# Worker 0 of 4
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --rank 0 --world_size 4 &

# Worker 1 of 4
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --rank 1 --world_size 4 &

# Worker 2 of 4
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --rank 2 --world_size 4 &

# Worker 3 of 4
python dataset_toolkits/download.py ObjaverseXL \
  --output_dir /datasets/objaversexl_sketchfab \
  --source sketchfab \
  --rank 3 --world_size 4 &

wait
```

## Troubleshooting

### Still Getting Authentication Prompts (GitHub)

1. Check token is set: `echo $GITHUB_TOKEN`
2. Verify token has correct permissions on GitHub
3. Try resetting git config: `git config --global --unset-all credential.helper`

### Downloads Still Failing (Sketchfab)

1. Increase max retries: `--max_retries 10`
2. Increase initial delay: `--retry_delay 5.0`
3. Check internet connection stability
4. Try downloading at different times (server load varies)

### Partial Downloads

If the script is interrupted, restart with the same command. It will skip already downloaded files (tracked in `metadata.csv` with `local_path` column).

## Output Structure

```
output_dir/
├── metadata.csv           # Full metadata with download status
├── downloaded_0.csv       # Downloaded files from worker 0
├── downloaded_1.csv       # Downloaded files from worker 1
└── raw/
    ├── github/            # GitHub repos (if source=github)
    │   └── repos/
    └── sketchfab/         # Sketchfab models (if source=sketchfab)
```

## Best Practices

1. **GitHub Downloads:**

   - Always use a token (avoid manual prompts)
   - Use `public_repo` scope for public repos only
   - Don't share your token

2. **Sketchfab Downloads:**

   - Start with smaller batches to test
   - Use parallel workers for large datasets
   - Download during off-peak hours if possible

3. **General:**

   - Monitor disk space (datasets can be large)
   - Keep terminal output for debugging
   - Check `downloaded_*.csv` files to verify success
