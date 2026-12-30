---
name: pdf-parsing
description: Extracts text from PDF files using PyPDF2.
---

# PDF Processing Skill

## When to use this skill
Use this skill when a user needs to extract text from a PDF file. 

## How to Use this Skill
This skill provides the `extract_text()` function in the `parse_pdf.py` script. Run it from the command line:

command
python skills/pdf-parsing/parse_pdf.py extract_text --file_path /path/to/document.pdf --pages all

### Parameters
- `file_path` (str): Path to the PDF file
- `pages` (str): Pages to extract - "all", "1-3" (range), or "1,2,3" (specific pages)

### Returns
JSON object with:
- `success` (bool): Whether extraction succeeded
- `file_path` (str): Path to the processed file
- `total_pages` (int): Total pages in PDF
- `extracted_pages` (int): Number of pages extracted
- `pages` (list): Array of {page: number, text: string} objects
