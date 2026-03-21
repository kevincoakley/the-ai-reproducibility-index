#!/usr/bin/env python

import sys
import json
import argparse

def main():
    """
    Remove the prompt from Google Vertex Batch reduce save space
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-output",
        dest="batch_output",
        help="Output file from Google Vertex Batch",
        type=str,
        required=True,
    )
    
    parser.add_argument(
        "--results-filename",
        dest="results_filename",
        help="Path of the file where the results are saved.",
        type=str,
        default="",
        required=True,
    )

    parsed_args = parser.parse_args()

    # read each line of the file one by one
    with open(parsed_args.batch_output, "r") as f:
        for line in f:

            json_data = json.loads(line)

            if 'text' in json_data['request']['contents'][0]['parts'][0]:
                del json_data['request']['contents'][0]['parts'][0]['text']
            
            # write json line to jsonl file
            with open(parsed_args.results_filename, "a", encoding="utf-8") as f:
                json.dump(json_data, f, ensure_ascii=False)
                f.write("\n")


if __name__ == "__main__":
    main()