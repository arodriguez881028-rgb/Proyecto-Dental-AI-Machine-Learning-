"""Avisos documentales ligados al PDF exacto; sin cambiar corpus ni guardas."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parent


def notice_for(source,*,pdf_dir=None,registry_path=None):
    pdf_dir=Path(pdf_dir or ROOT/'data/protocolos')
    registry_path=Path(registry_path or ROOT/'data/source_quality_review.json')
    if not isinstance(source,str) or Path(source).name!=source:return None
    try:
        registry=json.loads(registry_path.read_text())
        if not isinstance(registry,dict) or not isinstance(registry.get('documents'),dict):return None
        record=registry['documents'].get(source)
        if not isinstance(record,dict):return None
        pdf=(pdf_dir/source).resolve()
        if not pdf.is_relative_to(pdf_dir.resolve()):return None
        if hashlib.sha256(pdf.read_bytes()).hexdigest()!=record['pdf_sha256']:
            return {'status':'review_stale','message':'El PDF ha cambiado desde el cotejo de versión; es necesario revisarlo de nuevo.','current_source_url':None}
        local,latest=record.get('local_revision'),record.get('publisher_revision')
        if type(local) is not int or type(latest) is not int or latest<=local:return None
        url=record.get('publisher_url','');parsed=urlparse(url)
        if parsed.scheme!='https' or parsed.hostname not in {'www.aapd.org','aapd.org'}:url=None
        return {'status':'newer_editorial_revision_available',
            'message':f'Versión documental: este PDF declara revisión {local}; la editorial publica una revisión {latest}. Consulta la versión actual antes de interpretar su vigencia clínica.',
            'current_source_url':url}
    except (OSError,ValueError,TypeError,KeyError):return None
