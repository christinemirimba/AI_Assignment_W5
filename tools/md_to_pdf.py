"""
Simple Markdown to PDF converter using markdown + xhtml2pdf (pisa)

Usage:
    python md_to_pdf.py input.md output.pdf

This script will:
- Convert the markdown to HTML using python-markdown
- Wrap the HTML into a simple template
- Render the HTML to PDF using xhtml2pdf

Note: xhtml2pdf uses ReportLab under-the-hood. This approach avoids system dependencies like cairo.
"""

import os
import sys

try:
    import markdown
    from xhtml2pdf import pisa
except Exception as e:
    print("Missing required packages (markdown, xhtml2pdf). Install them with: pip install markdown xhtml2pdf")
    raise

HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
body {{ font-family: Arial, Helvetica, sans-serif; margin: 30px; }}
h1 {{ color: #003366; }}
h2 {{ color: #004488; }}
pre, code {{ background-color: #f7f7f7; padding: 6px; border-radius: 4px }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
th, td {{ border: 1px solid #ddd; padding: 8px; }}
th {{ background-color: #f2f2f2; text-align: left; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def convert_md_to_pdf(input_md_path, output_pdf_path):
    if not os.path.exists(input_md_path):
        raise FileNotFoundError(f"Input file not found: {input_md_path}")

    with open(input_md_path, 'r', encoding='utf-8') as f:
        md_content = f.read()

    html = markdown.markdown(md_content, extensions=["tables", "fenced_code", "nl2br"]) 
    html = HTML_TEMPLATE.format(body=html)

    with open(output_pdf_path, 'wb') as output_file:
        pisa_status = pisa.CreatePDF(html, dest=output_file)

    if pisa_status.err:
        print('WARNING: Errors occurred during PDF creation.')
    else:
        print(f'Successfully created PDF: {output_pdf_path}')


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        input_md = sys.argv[1]
        output_pdf = sys.argv[2]
    else:
        base_dir = os.path.dirname(__file__) or '.'
        input_md = os.path.join(base_dir, '..', 'AI_Development_Workflow_Assignment_FINAL.md')
        input_md = os.path.abspath(input_md)
        output_pdf = os.path.join(base_dir, '..', 'AI_Development_Workflow_Assignment.pdf')

    convert_md_to_pdf(input_md, output_pdf)

    # Exit with success/failure code
    sys.exit(0)
