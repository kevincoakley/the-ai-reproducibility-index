#!/usr/bin/env python

import json
import argparse
import yaml
import csv
import re

CONTROL_CHARS = re.compile(r"[\x00-\x1f]")


def repair_json(text):
    text = CONTROL_CHARS.sub("", text)
    text = re.sub(r"(?:\\u0018)+", "", text)
    text = re.sub(r"\\u[0-9a-fA-F]*$", "", text)
    text = text.rstrip("\\")

    # Keep removing characters from the end until it parses, up to 1000 chars back
    for i in range(len(text), max(0, len(text) - 1000), -1):
        substr = text[:i]
        quotes_count = substr.count('"') - substr.count('\\"')
        suffixes = [""]
        if quotes_count % 2 != 0:
            suffixes.append('"')

        for s in suffixes:
            for closures in ["", "}", "]}", "}]}", '}"]}', '"]}', '}"', '}"}']:
                try:
                    return json.loads(substr + s + closures)
                except json.JSONDecodeError:
                    pass
    return None


def main():
    """
    Converts the output of Google Vertex Batch to the results format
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

    parser.add_argument(
        "--prompt",
        dest="prompt_file",
        help="Text file that contains the LLM prompt",
        default="prompt.txt",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--questions",
        dest="questions_file",
        help="Yaml file containing the questions to ask the LLM.",
        default="questions.yaml",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--papers-list-csv",
        dest="papers_list_csv",
        help="Path to the papers list CSV file",
        type=str,
        required=True,
    )

    parsed_args = parser.parse_args()

    paper_metadata = {}
    with open(parsed_args.papers_list_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename_no_ext = row["Filename"]
            if filename_no_ext.endswith(".pdf"):
                filename_no_ext = filename_no_ext[:-4]
            paper_metadata[filename_no_ext] = {
                "title": row.get("Title", ""),
                "authors": row.get("Authors", ""),
                "pdf_url": row.get("PDF_URL", ""),
            }

    json_out = {}
    model = ""
    temperature = -1
    top_p = -1

    # read each line of the file one by one
    with open(parsed_args.batch_output, "r", encoding="utf-8") as f:
        for line in f:

            json_data = json.loads(line)

            text = json_data["response"]["candidates"][0]["content"]["parts"][0]["text"]
            clean_text = CONTROL_CHARS.sub("", text)

            try:
                json_out[json_data["key"]] = json.loads(clean_text)
            except json.JSONDecodeError as e:
                print(
                    f"Error decoding JSON for {json_data['key']}: {e}. Attempting repair..."
                )
                repaired = repair_json(text)
                if repaired is not None:
                    print(f"Successfully repaired JSON for {json_data['key']}")
                    json_out[json_data["key"]] = repaired
                else:
                    print(f"Failed to repair JSON for {json_data['key']}")
                    json_out[json_data["key"]] = {
                        "error": "JSONDecodeError",
                        "raw_text": text,
                    }

            input_tokens = json_data["response"]["usageMetadata"]["promptTokenCount"]
            thoughts_tokens = json_data["response"]["usageMetadata"][
                "thoughtsTokenCount"
            ]
            output_tokens = json_data["response"]["usageMetadata"][
                "candidatesTokenCount"
            ]

            input_cost = (input_tokens / 1_000_000) * 0.15
            thoughts_cost = (thoughts_tokens / 1_000_000) * 1.25
            output_cost = (output_tokens / 1_000_000) * 1.25

            json_out[json_data["key"]]["input_tokens"] = input_tokens
            json_out[json_data["key"]]["thoughts_tokens"] = thoughts_tokens
            json_out[json_data["key"]]["output_tokens"] = output_tokens
            json_out[json_data["key"]]["cost"] = round(
                input_cost + thoughts_cost + output_cost, 6
            )

            if json_data["key"] in paper_metadata:
                json_out[json_data["key"]]["title"] = paper_metadata[json_data["key"]][
                    "title"
                ]
                json_out[json_data["key"]]["authors"] = paper_metadata[
                    json_data["key"]
                ]["authors"]
                json_out[json_data["key"]]["pdf_url"] = paper_metadata[
                    json_data["key"]
                ]["pdf_url"]

            model = json_data["response"]["modelVersion"]

            if "temperature" in json_data["request"]["generationConfig"]:
                temperature = json_data["request"]["generationConfig"]["temperature"]
            if "topP" in json_data["request"]["generationConfig"]:
                top_p = json_data["request"]["generationConfig"]["topP"]

    # Alphabetize the results
    json_out = dict(sorted(json_out.items()))

    # Read the prompt
    with open(parsed_args.prompt_file, "r") as file:
        prompt = file.read()

    # Read the questions from the questions.yaml file
    with open(parsed_args.questions_file) as f:
        questions_yaml = yaml.safe_load(f)

    # Create the questions string
    questions = questions_yaml["prompt"] + "\n\n"
    for question in questions_yaml["questions"]:
        questions += question["question"] + " " + question["return"] + "\n"

    json_out["model"] = model
    json_out["prompt"] = prompt
    json_out["questions"] = questions
    json_out["temperature"] = temperature
    json_out["top_p"] = top_p

    # write json_out to a file:
    with open(parsed_args.results_filename, "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
