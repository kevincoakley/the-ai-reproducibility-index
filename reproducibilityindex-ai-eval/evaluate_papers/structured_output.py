#!/usr/bin/env python

from pydantic import BaseModel
from typing import List

class Author(BaseModel):
    first_name: str
    last_name: str
    email: str
    institution: str
    department: str
    city: str
    country: str
    first_author: bool

class SubElement(BaseModel):
    result: int
    paper_text: str

class StructuredOutput(BaseModel):
    authors_list: List[Author]
    research_type: SubElement
    affiliation: SubElement
    pseudocode: SubElement
    open_source_code: SubElement
    open_datasets: SubElement
    dataset_splits: SubElement
    hardware_specification: SubElement
    software_dependencies: SubElement
    experiment_setup: SubElement
