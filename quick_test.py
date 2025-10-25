#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

# Adiciona o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def quick_test():
    """Teste rápido do sistema"""
    print("🔍 Teste Rápido do Snake AI")
    print("=" * 40)
    
    # Testa importações básicas
    try:
        import pygame
        import numpy as np
        import matplotlib
        print("✅ Importações básicas: OK")
    except ImportError as e:
        print(f"❌ Importações básicas: {e}")
        return False
    
    # Testa SnakeGame
    try:
        from snake_game import SnakeGame
        print("✅ SnakeGame: OK")
    except ImportError as e:
        print(f"❌ SnakeGame: {e}")
        return False
    
    # Testa NeuralNetwork
    try:
        from neural_network import NeuralNetwork
        print("✅ NeuralNetwork: OK")
    except ImportError as e:
        print(f"❌ NeuralNetwork: {e}")
        return False
    
    # Testa criação de objetos
    try:
        # Testa rede neural
        nn = NeuralNetwork()
        test_input = np.zeros(24)
        output = nn.predict(test_input)
        print(f"✅ Rede neural funcional: OK (ação: {output})")
    except Exception as e:
        print(f"❌ Rede neural funcional: {e}")
        return False
    
    # Testa jogo
    try:
        game = SnakeGame(render=False)
        state = game.reset()
        print(f"✅ Jogo funcional: OK (estado: {len(state)} dimensões)")
        
        # Testa um passo
        action = 0
        next_state, reward, done = game.step(action)
        print(f"✅ Step funcional: OK (reward: {reward}, done: {done})")
        
        game.close()
    except Exception as e:
        print(f"❌ Jogo funcional: {e}")
        return False
    
    print("=" * 40)
    print("🎉 Todos os testes passaram! O sistema está funcionando corretamente.")
    print("🚀 Execute: python main.py")
    return True

if __name__ == "__main__":
    quick_test()