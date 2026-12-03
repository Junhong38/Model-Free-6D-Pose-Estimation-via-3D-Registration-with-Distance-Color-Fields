import os
import argparse
import time
import urllib.request
import urllib.error
import http.client
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pandas as pd
import objaverse.xl as oxl
from utils import get_file_hash


# Monkey-patch urllib to handle incomplete reads better
_original_http_response_read = http.client.HTTPResponse.read


def _patched_http_response_read(self, amt=None):
    """Patched HTTPResponse.read with retry on IncompleteRead."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return _original_http_response_read(self, amt)
        except http.client.IncompleteRead as e:
            if attempt < max_retries - 1:
                print(f"  ⚠ Incomplete read, retrying... (attempt {attempt + 1}/{max_retries})")
                time.sleep(1 * (2**attempt))
                # Try to recover the partial data
                if hasattr(e, "partial"):
                    continue
            raise


http.client.HTTPResponse.read = _patched_http_response_read


def add_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--source",
        type=str,
        default="sketchfab",
        help="Data source to download annotations from (github, sketchfab)",
    )
    parser.add_argument(
        "--github_token",
        type=str,
        default=None,
        help="GitHub personal access token for authentication (or set GITHUB_TOKEN env var)",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Maximum number of retries for failed downloads",
    )
    parser.add_argument(
        "--retry_delay",
        type=float,
        default=2.0,
        help="Initial delay between retries in seconds (exponential backoff)",
    )


def setup_github_auth(github_token=None):
    """Setup GitHub authentication for git operations."""
    token = github_token or os.environ.get("GITHUB_TOKEN")

    if token:
        # Set git credential helper to use the token
        git_credential = f"https://oauth2:{token}@github.com"
        os.environ["GIT_ASKPASS"] = "echo"
        os.environ["GIT_USERNAME"] = "oauth2"
        os.environ["GIT_PASSWORD"] = token

        # Configure git to use credential helper
        os.system("git config --global credential.helper store 2>/dev/null")
        os.system(
            f"git config --global url.'{git_credential}'.insteadOf 'https://github.com' 2>/dev/null"
        )

        print(f"✓ GitHub authentication configured with token")
        return True
    else:
        print("⚠ Warning: No GitHub token provided. You may be prompted for credentials.")
        print("  Set GITHUB_TOKEN environment variable or use --github_token argument")
        return False


def download_with_retry(download_func, max_retries=5, retry_delay=2.0, **kwargs):
    """Retry wrapper for download operations with exponential backoff."""
    last_error = None

    for attempt in range(max_retries):
        try:
            return download_func(**kwargs)
        except (urllib.error.URLError, ConnectionError, TimeoutError, Exception) as e:
            last_error = e
            error_str = str(e)

            # Check if it's a retryable error
            if (
                "IncompleteRead" in error_str
                or "Connection" in error_str
                or "Timeout" in error_str
            ):
                wait_time = retry_delay * (2**attempt)  # Exponential backoff
                print(f"  ⚠ Download failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    print(f"  ⏳ Retrying in {wait_time:.1f} seconds...")
                    time.sleep(wait_time)
                    continue
            else:
                # Non-retryable error, raise immediately
                raise

    # All retries exhausted
    raise Exception(f"Download failed after {max_retries} attempts: {last_error}")


def get_metadata(source, **kwargs):
    if source == "sketchfab":
        metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_sketchfab.csv")
    elif source == "github":
        metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_github.csv")
    else:
        raise ValueError(f"Invalid source: {source}")
    return metadata


def download(
    metadata,
    output_dir,
    source="sketchfab",
    github_token=None,
    max_retries=5,
    retry_delay=2.0,
    **kwargs,
):
    os.makedirs(os.path.join(output_dir, "raw"), exist_ok=True)

    # Setup GitHub authentication if using GitHub source
    if source == "github":
        setup_github_auth(github_token)

    # download annotations
    print("📋 Fetching annotations...")
    annotations = oxl.get_annotations()
    annotations = annotations[annotations["sha256"].isin(metadata["sha256"].values)]
    print(f"✓ Found {len(annotations)} objects to download")

    # download objects with built-in error handling
    print("⬇️  Starting downloads...")
    print(f"   Using up to {max_retries} retries with {retry_delay}s initial delay")

    file_paths = {}
    failed_objects = []

    # Process in batches to handle failures gracefully
    batch_size = 10
    annotations_list = annotations.to_dict("records")

    for i in range(0, len(annotations_list), batch_size):
        batch = annotations_list[i : i + batch_size]
        batch_df = pd.DataFrame(batch)

        print(
            f"\n📦 Processing batch {i//batch_size + 1}/{(len(annotations_list)-1)//batch_size + 1} ({len(batch)} objects)"
        )

        for retry_attempt in range(max_retries):
            try:
                batch_paths = oxl.download_objects(
                    batch_df,
                    download_dir=os.path.join(output_dir, "raw"),
                    save_repo_format="zip",
                )
                file_paths.update(batch_paths)
                print(f"   ✓ Batch completed successfully")
                break
            except Exception as e:
                error_msg = str(e)
                if retry_attempt < max_retries - 1:
                    wait_time = retry_delay * (2**retry_attempt)
                    print(
                        f"   ⚠ Batch failed (attempt {retry_attempt + 1}/{max_retries}): {error_msg[:100]}"
                    )
                    print(f"   ⏳ Retrying in {wait_time:.1f} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"   ❌ Batch failed after {max_retries} attempts")
                    failed_objects.extend(
                        [obj.get("fileIdentifier", obj.get("sha256", "unknown")) for obj in batch]
                    )

    downloaded = {}
    metadata = metadata.set_index("file_identifier")
    for k, v in file_paths.items():
        sha256 = metadata.loc[k, "sha256"]
        downloaded[sha256] = os.path.relpath(v, output_dir)

    print(f"\n✅ Summary:")
    print(f"   Successfully downloaded: {len(downloaded)} objects")
    if failed_objects:
        print(f"   Failed: {len(failed_objects)} objects")
        print(
            f"   Failed object IDs: {', '.join(failed_objects[:10])}{'...' if len(failed_objects) > 10 else ''}"
        )

    return pd.DataFrame(downloaded.items(), columns=["sha256", "local_path"])


def foreach_instance(
    metadata, output_dir, func, max_workers=None, desc="Processing objects"
) -> pd.DataFrame:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    import tempfile
    import zipfile

    # load metadata
    metadata = metadata.to_dict("records")

    # processing objects
    records = []
    max_workers = max_workers or os.cpu_count()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor, tqdm(
            total=len(metadata), desc=desc
        ) as pbar:

            def worker(metadatum):
                try:
                    local_path = metadatum["local_path"]
                    sha256 = metadatum["sha256"]
                    if local_path.startswith("raw/github/repos/"):
                        path_parts = local_path.split("/")
                        file_name = os.path.join(*path_parts[5:])
                        zip_file = os.path.join(output_dir, *path_parts[:5])
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            with zipfile.ZipFile(zip_file, "r") as zip_ref:
                                zip_ref.extractall(tmp_dir)
                            file = os.path.join(tmp_dir, file_name)
                            record = func(file, sha256)
                    else:
                        file = os.path.join(output_dir, local_path)
                        record = func(file, sha256)
                    if record is not None:
                        records.append(record)
                    pbar.update()
                except Exception as e:
                    print(f"Error processing object {sha256}: {e}")
                    pbar.update()

            executor.map(worker, metadata)
            executor.shutdown(wait=True)
    except:
        print("Error happened during processing.")

    return pd.DataFrame.from_records(records)
