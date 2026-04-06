from huggingface_hub import hf_hub_download
import os

def download_amazon_beauty():
    os.makedirs("data/raw", exist_ok=True)
    
    print("Downloading reviews file...")
    hf_hub_download(
        repo_id="McAuley-Lab/Amazon-Reviews-2023",
        repo_type="dataset",
        filename="raw/review_categories/All_Beauty.jsonl",
        local_dir="data/raw"
    )
    
    print("Downloading metadata file...")
    hf_hub_download(
        repo_id="McAuley-Lab/Amazon-Reviews-2023",
        repo_type="dataset",
        filename="raw/meta_categories/meta_All_Beauty.jsonl",
        local_dir="data/raw"
    )
    
    print("Download complete.")

if __name__ == "__main__":
    download_amazon_beauty()