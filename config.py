#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Configurações do jogo Snake com Algoritmo Genético
"""

# Configurações do jogo
GAME_CONFIG = {
    'width': 600,
    'height': 600,
    'grid_size': 20,
    'fps': 60,
    'max_steps_without_food': 100
}

# Configurações da Rede Neural
NEURAL_NETWORK_CONFIG = {
    'input_nodes': 24,
    'hidden_nodes': 16,
    'output_nodes': 4,
    'activation_function': 'tanh'
}

# Configurações do Algoritmo Genético
GENETIC_CONFIG = {
    'population_size': 50,
    'generations': 100,
    'mutation_rate': 0.1,
    'crossover_rate': 0.7,
    'elitism_count': 2,
    'tournament_size': 5
}

# Configurações de Modelo
MODEL_CONFIG = {
    'save_dir': 'saved_models',
    'model_format': 'json',
    'auto_save_frequency': 10,
    'max_saved_models': 5
}

# Cores
COLORS = {
    'background': (15, 15, 15),
    'grid': (40, 40, 40),
    'snake_head': (50, 205, 50),
    'snake_body': (34, 139, 34),
    'food': (220, 20, 60),
    'text': (255, 255, 255),
    'wall': (100, 100, 100)
}