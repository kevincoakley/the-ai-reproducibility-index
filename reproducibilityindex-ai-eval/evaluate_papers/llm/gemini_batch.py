#!/usr/bin/env python

import json
import os
import copy
from typing import Any, Dict

# Import the structured output schema for model responses
from pydantic import BaseModel
from evaluate_papers.structured_output import StructuredOutput

# =============================================================================
# Gemini Batch Processing
# =============================================================================
# This module creates JSONL files for batch inference with Gemini models.
# =============================================================================

class GeminiBatch:
    """
    Base class for Gemini LLM clients.
    Handles configuration and evaluation logic shared by all Gemini endpoints.
    """
    def __init__(self, project_id, region, model, structured_output, batch_file_name, temperature, top_p):
        # Store the model name or ID to use for generation
        self.project_id = project_id
        self.region = region
        self.model = model
        self.structured_output = structured_output
        self.temperature = temperature
        self.top_p = top_p
        self.batch_file_path = f"batch/{batch_file_name}"

        self.results_filename = "results/gemini_batch/gemini_batch_result_%s.json"
        self.errors_filename = "results/gemini_batch/gemini_batch_errors_%s.json"

        # if self.batch_file_path exists, remove it
        if os.path.exists(self.batch_file_path):
            os.remove(self.batch_file_path)

    def gemini_config(self):
        """
        Helper to build the generation config dictionary for Gemini models.
        Supports structured output, temperature, and top_p sampling.
        """
        gemini_config = {}

        if self.structured_output:
            # Request JSON output and provide schema for validation
            gemini_config["responseMimeType"] = "application/json"
            gemini_config["responseSchema"] = GeminiBatch.make_vertex_response_schema_from_models(StructuredOutput)

        if self.temperature != -1:
            gemini_config["temperature"] = self.temperature
        if self.top_p != -1:
            gemini_config["topP"] = self.top_p

        return gemini_config

    def evaluate_papers(self, paper_id, prompt, paper_text, questions):
        """
        Run the Gemini model on a paper and questions, returning the structured response.
        Handles both text and PDF (multimodal) inputs depending on subclass.
        """
        record = {
            "key": str(paper_id),
            "request": {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": f"{prompt}\n{paper_text}\n{questions}"}],
                    }
                ],
                "generationConfig": self.gemini_config()
            },
        }

        # write json line to jsonl file
        with open(self.batch_file_path, "a", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")

        # Return empty response and 0 tokens for batch processing
        return {}, 0, 0, 0

    @staticmethod
    def _drop_key_recursive(obj: Any, key: str) -> Any:
        """
        Recursively drop a key from a dictionary or list.
        """
        if isinstance(obj, dict):
            return {k: GeminiBatch._drop_key_recursive(v, key) for k, v in obj.items() if k != key}
        if isinstance(obj, list):
            return [GeminiBatch._drop_key_recursive(v, key) for v in obj]
        return obj


    @staticmethod
    def _inline_refs(schema: Any, defs: Dict[str, Any]) -> Any:
        """
        Recursively replace {"$ref": "#/$defs/Name"} with a deep-copied, fully-inlined
        version of defs["Name"].
        """
        if isinstance(schema, list):
            return [GeminiBatch._inline_refs(x, defs) for x in schema]

        if not isinstance(schema, dict):
            return schema

        # If this node is a pure $ref (common), replace it.
        if "$ref" in schema:
            ref = schema["$ref"]
            if ref.startswith("#/$defs/"):
                key = ref.split("/")[-1]
                if key not in defs:
                    raise KeyError(f"Missing $defs entry for {key}")
                # Merge: resolved ref plus any sibling constraints next to $ref (rare but valid)
                resolved = copy.deepcopy(defs[key])
                resolved = GeminiBatch._inline_refs(resolved, defs)
                siblings = {k: v for k, v in schema.items() if k != "$ref"}
                if siblings:
                    siblings = GeminiBatch._inline_refs(siblings, defs)
                    resolved.update(siblings)
                return resolved

        # Otherwise recurse into children
        return {k: GeminiBatch._inline_refs(v, defs) for k, v in schema.items()}


    @staticmethod
    def make_vertex_response_schema_from_models(model: type[BaseModel]) -> dict:
        """
        Generic: works for any Pydantic model, keeps required fields, inlines $refs,
        removes $defs, and strips titles to match the minimal Vertex-style schema.
        """
        raw = model.model_json_schema()
        defs = raw.get("$defs", {})

        inlined = GeminiBatch._inline_refs(raw, defs)
        inlined.pop("$defs", None)  # remove after inlining

        # Strip titles everywhere
        inlined = GeminiBatch._drop_key_recursive(inlined, "title")

        # Return just what Vertex wants at the root
        return {
            "type": inlined.get("type", "object"),
            "properties": inlined.get("properties", {}),
            "required": inlined.get("required", []),
        }
