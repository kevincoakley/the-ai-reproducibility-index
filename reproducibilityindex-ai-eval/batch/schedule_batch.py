from google import genai
from google.genai import types
from google.cloud import storage
import time
import yaml
import argparse

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        dest="config_file",
        help="Configuration file for the LLM service to use for evaluation.",
        type=str,
        required=True,
    )

    parsed_args = parser.parse_args()

    # Read the configuration file
    with open(parsed_args.config_file) as f:
        config = yaml.safe_load(f)

    # Upload the batch file to GCS
    print(f"Uploading batch file to GCS: {config['batch_file_name']} to bucket {config['input_bucket']}")
    storage_client = storage.Client()
    bucket = storage_client.bucket(config["input_bucket"])
    blob = bucket.blob(config["batch_file_name"])
    blob.upload_from_filename(config['batch_file_name'], timeout=600)

    # Initialize Vertex AI Client
    client = genai.Client(
        vertexai=True, 
        project=config["project_id"], 
        location=config["region"]
    )

    # Submit the batch job
    print(f"Submitting batch job for model {config['model']['name']} to project {config['project_id']} and region {config['region']}")
    batch_job = client.batches.create(
        model=config["model"]["name"],
        src=f"gs://{config['input_bucket']}/{config['batch_file_name']}",
        config=types.CreateBatchJobConfig(
            dest=f"gs://{config['output_bucket']}/",
            display_name=config["batch_inference_display_name"]
        )
    )

    print(f"Batch Job Submitted. Job Name: {batch_job.name}")

    # Poll for completion
    while True:
        job_status = client.batches.get(name=batch_job.name)
        print(f"Current State: {job_status.state}")
        
        if job_status.state == "JOB_STATE_SUCCEEDED":
            print("Job Completed!")
            print(f"Results located at: {job_status}")
            break
        elif job_status.state in ["JOB_STATE_FAILED", "JOB_STATE_CANCELLED"]:
            print(f"Job Failed: {job_status.error}")
            break
            
        time.sleep(60) # Check every minute


if __name__ == "__main__":
    main()
