"""Descarga acotada de NLI ONNX público, sin enviar corpus o consultas."""
import argparse,hashlib,json,ssl,urllib.request
from pathlib import Path
REPO='MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli'
REVISION='0a71e92a985b6e1ad1828cf67ce9c459639c1dca'
FILES={'onnx/model.onnx':428127016,'onnx/tokenizer.json':17082854,'onnx/config.json':921,'README.md':6741}
ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true');args=parser.parse_args()
    dest=Path.home()/'.cache/dental-ai/minilm-nli'/REVISION
    if not args.download:
        print(json.dumps({'model':REPO,'revision':REVISION,'download_bytes':sum(FILES.values()),'cache':str(dest),'action':'Usar --download para descargar pesos públicos, sin coste de inferencia.'},indent=2));return
    import certifi
    ctx=ssl.create_default_context(cafile=certifi.where());dest.mkdir(parents=True,exist_ok=True);manifest={}
    for name,size in FILES.items():
        path=dest/Path(name).name
        if not path.exists():
            part=path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true',context=ctx,timeout=60) as response,part.open('wb') as stream:
                total=0
                while chunk:=response.read(1024*1024):
                    total+=len(chunk)
                    if total>size:raise ValueError('Descarga excede tamaño esperado')
                    stream.write(chunk)
            if total!=size:raise ValueError('Descarga incompleta')
            part.rename(path)
        if path.stat().st_size!=size:raise ValueError('Tamaño inesperado en cache')
        manifest[path.name]={'bytes':size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT/'.runtime').mkdir(exist_ok=True)
    (ROOT/'.runtime/nli_model.json').write_text(json.dumps({'repo':REPO,'revision':REVISION,'cache_dir':str(dest),'files':manifest},indent=2))
    print('Modelo local preparado; no se ha enviado documentación.')


if __name__=='__main__':main()
