from google.cloud import aiplatform
from google.cloud import storage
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

    # Initialize aiplatform
    aiplatform.init(project=config["project_id"], location=config["region"])

    # List recent batch jobs in the project/region
    jobs = aiplatform.BatchPredictionJob.list()

    target_job = None
    for job in jobs:
        if job.display_name == config["batch_inference_display_name"]:
            target_job = job
            break

    if target_job:
        print(
            f"Found Job: {target_job.name} ({target_job.display_name}) with state {target_job.state.name}"
        )

        if target_job.state.name != "JOB_STATE_SUCCEEDED":
            print(
                f"Job has not succeeded. Current state: {target_job.state.name}. Quitting."
            )
            return

        gcs_output_directory = getattr(
            target_job.output_info, "gcs_output_directory", None
        )

        if gcs_output_directory:
            print(
                f"Downloading results from exact job directory: {gcs_output_directory}"
            )

            storage_client = storage.Client()

            # Parse gs://bucket-name/prefix path
            path_without_scheme = gcs_output_directory.replace("gs://", "", 1)
            parts = path_without_scheme.split("/", 1)
            bucket_name = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""

            bucket = storage_client.bucket(bucket_name)
            blobs = bucket.list_blobs(prefix=prefix)

            for blob in blobs:
                destination_file_name = blob.name.split("/")[-1]
                if destination_file_name:  # skip directories
                    if destination_file_name == "predictions.jsonl":
                        destination_file_name = f"{config['batch_inference_display_name']}_predictions.jsonl"

                    print(f"Downloading {blob.name} to {destination_file_name}")
                    blob.download_to_filename(destination_file_name)
        else:
            print("Job has no exact destination URI in outputInfo.")
    else:
        print("Job has no destination URI.")


if __name__ == "__main__":
    main()
