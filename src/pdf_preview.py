"""Vista local de una página física original, sin alterar el PDF."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent


def render_original_page(source, page, pdf_dir=None):
    pdf_dir=Path(pdf_dir or ROOT/'data/protocolos').resolve()
    if not isinstance(source,str) or Path(source).name!=source or type(page) is not int or page<1:
        raise ValueError('Referencia documental no válida')
    pdf=(pdf_dir/source).resolve()
    if not pdf.is_relative_to(pdf_dir) or not pdf.is_file():raise ValueError('PDF fuera del corpus o ausente')
    if page>len(PdfReader(pdf).pages):raise ValueError('Página fuera del documento')
    poppler=shutil.which('pdftoppm')
    if poppler:
        try:
            with tempfile.TemporaryDirectory(prefix='dental-page-') as folder:
                prefix=Path(folder)/'page'
                subprocess.run([poppler,'-f',str(page),'-l',str(page),'-singlefile','-scale-to','1600','-png',str(pdf),str(prefix)],
                               check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=5)
                return prefix.with_suffix('.png').read_bytes()
        except (OSError,subprocess.SubprocessError):
            pass
    # Fallback ya incluido mediante pdfplumber; no requiere sistema Poppler.
    import pypdfium2 as pdfium
    from io import BytesIO
    doc=pdfium.PdfDocument(str(pdf));p=None;bitmap=None
    try:
        p=doc[page-1];bitmap=p.render(scale=1.5);img=bitmap.to_pil();out=BytesIO();img.save(out,format='PNG');return out.getvalue()
    finally:
        if bitmap is not None:bitmap.close()
        if p is not None:p.close()
        doc.close()
