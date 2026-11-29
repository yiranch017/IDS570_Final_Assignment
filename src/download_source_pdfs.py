"""Download the four official corpus PDFs and retain provenance without changing the frozen analysis texts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import requests
from pypdf import PdfReader
from run_pilot import write_csv

ROOT=Path(__file__).resolve().parents[1]
PDF=ROOT/'data/original_pdfs'

def download(row):
    path=PDF/f"{row['document_id']}.pdf"
    result={'document_id':row['document_id'],'url':row['url'],'retrieved_on':'2026-11-28',
            'status':'','pdf_pages':'','sha256':'','bytes':'','notes':''}
    try:
        response=requests.get(row['url'],timeout=30)
        response.raise_for_status()
        if not response.content.startswith(b'%PDF'):
            raise ValueError('Response is not a PDF')
        path.write_bytes(response.content)
        pages=len(PdfReader(path).pages)
        result.update(status='downloaded',pdf_pages=pages,sha256=hashlib.sha256(response.content).hexdigest(),bytes=len(response.content))
        if pages!=int(row['source_pdf_pages']):
            result['notes']='PAGE COUNT DIFFERS FROM FROZEN SNAPSHOT: investigate before substituting this binary.'
    except Exception as exc:
        result.update(status='not_downloaded',notes=str(exc))
    return result

if __name__=='__main__':
    PDF.mkdir(parents=True,exist_ok=True)
    with (ROOT/'outputs/expanded/source_manifest.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['source_pdf_pages']]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(download,rows))
    write_csv(ROOT/'outputs/expanded/original_pdf_download_log.csv',results)
    print(json.dumps(results,indent=2))
