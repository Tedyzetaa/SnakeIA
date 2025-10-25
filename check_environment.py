#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

def check_environment():
    print("🔍 Verificando ambiente Snake AI...")
    
    # Verifica Python
    print(f"🐍 Python: {sys.version}")
    
    # Verifica dependências
    dependencies = {
        'pygame': 'Pygame',
        'numpy': 'NumPy', 
        'matplotlib': 'Matplotlib'
    }
    
    all_ok = True
    for package, name in dependencies.items():
        try:
            __import__(package)
            print(f"✅ {name}: OK")
        except ImportError:
            print(f"❌ {name}: FALTA")
            all_ok = False
    
    # Verifica arquivos do projeto
    required_files = [
        'main.py', 'config.py', 'snake_game.py', 
        'neural_network.py', 'genetic_algorithm.py',
        'visualization.py', 'model_manager.py'
    ]
    
    print("\n📁 Verificando arquivos do projeto...")
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}: OK")
        else:
            print(f"❌ {file}: FALTA")
            all_ok = False
    
    if all_ok:
        print("\n🎉 Ambiente configurado corretamente!")
        print("Execute: python main.py")
    else:
        print("\n⚠️  Alguns problemas foram encontrados.")
        print("Execute: conda install -c conda-forge pygame numpy matplotlib")
    
    return all_ok

if __name__ == "__main__":
    check_environment()