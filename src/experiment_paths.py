"""Salidas nuevas para réplicas; nunca sobrescribir informes históricos."""
import argparse
from pathlib import Path


def output_directory(default):
    parser=argparse.ArgumentParser(description='Experimento local; las salidas existentes no se sobrescriben.')
    parser.add_argument('--output-dir',type=Path,default=default)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    return args.output_dir
