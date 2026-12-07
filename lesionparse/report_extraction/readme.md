# Report extraction prompt

LesionParse learns from routine radiology reports that a language model first converts into
question-answer records (Supp. I of the paper). This folder holds the prompt of that step:

- `prompt.txt`: the system prompt and the user prompt, in full.
- `region_ontology.json`: the 38 anatomical regions a record can be assigned to, with the
  TotalSegmentator classes that locate each region in the CT.

For every report, the user prompt is followed by `INPUT:` and a JSON object with the region
ontology, the names of the 117 TotalSegmentator classes, and the report text. The model answers
with JSON records, each with a question, an answer, a region and its anchor classes.

Reports and extraction code are not part of this release for data privacy reasons.
