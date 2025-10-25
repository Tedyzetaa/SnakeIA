#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
import sys

def install_package(package):
    """Instala um pacote usando pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} instalado com sucesso")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Falha ao instalar {package}")
        return False

def main():
    print("Instalando dependências do Snake AI...")
    
    packages = [
        "pygame",
        "numpy", 
        "matplotlib"
    ]
    
    success_count = 0
    for package in packages:
        if install_package(package):
            success_count += 1
    
    print(f"\nInstalação concluída: {success_count}/{len(packages)} pacotes instalados")
    
    if success_count == len(packages):
        print("✓ Todas as dependências foram instaladas com sucesso!")
        print("Execute: python main.py")
    else:
        print("⚠ Algumas dependências não puderam ser instaladas.")

if __name__ == "__main__":
    main()