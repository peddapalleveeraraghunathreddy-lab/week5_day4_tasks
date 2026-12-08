from pathlib import Path
from pypdf import PdfReader

pdf_folder = Path("../Task3_Golden_Dataset/source_pdfs")

for pdf_file in pdf_folder.glob("*.pdf"):
    print("\n" + "=" * 60)
    print("FILE:", pdf_file.name)
    print("=" * 60)

    reader = PdfReader(str(pdf_file))

    for page_number, page in enumerate(reader.pages, start=1):
        print(f"\nPAGE {page_number}")
        print(page.extract_text())