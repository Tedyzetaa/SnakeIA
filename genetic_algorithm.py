#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import random
import os
import sys

# Adiciona o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from snake_game import SnakeGame
    from neural_network import NeuralNetwork
    from model_manager import ModelManager
    from config import GENETIC_CONFIG
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    # Configurações padrão caso import falhe
    GENETIC_CONFIG = {
        'population_size': 50,
        'generations': 100,
        'mutation_rate': 0.1,
        'crossover_rate': 0.7,
        'elitism_count': 2,
        'tournament_size': 5
    }


class GeneticAlgorithm:
    def __init__(self):
        self.population_size = GENETIC_CONFIG['population_size']
        self.generations = GENETIC_CONFIG['generations']
        self.mutation_rate = GENETIC_CONFIG['mutation_rate']
        self.crossover_rate = GENETIC_CONFIG['crossover_rate']
        self.elitism_count = GENETIC_CONFIG['elitism_count']
        self.tournament_size = GENETIC_CONFIG['tournament_size']
        
        # Gerenciador de modelos
        self.model_manager = ModelManager()
        
        # Inicializa população
        self.population = [NeuralNetwork() for _ in range(self.population_size)]
        self.fitness_scores = np.zeros(self.population_size)
        self.best_individual = None
        self.best_fitness = -np.inf
        self.best_generation = 0
        
        # Histórico para visualização
        self.history = {
            'best_fitness': [],
            'average_fitness': [],
            'diversity': [],
            'best_scores': []
        }
        
        print(f"✅ Algoritmo Genético inicializado: População={self.population_size}")

    def get_training_stats(self):
        """Retorna estatísticas atuais do treinamento para o dashboard"""
        if not self.history['best_fitness']:
            return None
        
        return {
            'best_fitness': self.best_fitness,
            'average_fitness': self.history['average_fitness'][-1] if self.history['average_fitness'] else 0,
            'diversity': self.history['diversity'][-1] if self.history['diversity'] else 0,
            'best_score': self.history['best_scores'][-1] if self.history['best_scores'] else 0,
            'population_size': self.population_size,
            'mutation_rate': self.mutation_rate,
            'crossover_rate': self.crossover_rate,
            'generation': len(self.history['best_fitness'])
        }

    def evaluate_fitness(self, individual, games=1, max_steps=500):
        """Avalia o fitness de um indivíduo jogando o jogo"""
        total_fitness = 0
        best_score = 0
        
        for game_num in range(games):
            try:
                game = SnakeGame(render=False)
                state = game.reset()
                steps = 0
                game_fitness = 0
                
                while steps < max_steps:
                    action = individual.predict(state)
                    state, reward, done = game.step(action)
                    game_fitness += reward
                    steps += 1
                    
                    if done:
                        break
                
                # Atualiza melhor score
                if game.score > best_score:
                    best_score = game.score
                
                # Cálculo do fitness - balanceado entre score e sobrevivência
                fitness = (game.score * 20 +          # Recompensa por comer
                          steps * 0.1 +              # Pequena recompensa por sobreviver
                          max(0, game_fitness))      # Garante que não seja negativo
                
                total_fitness += fitness
                
                # Limpa o jogo
                game.close()
                
            except Exception as e:
                print(f"⚠️  Erro no jogo {game_num + 1}: {e}")
                total_fitness += 0  # Fitness zero em caso de erro
        
        avg_fitness = total_fitness / games
        individual.fitness = avg_fitness
        individual.best_score = best_score  # Armazena o melhor score
        
        return avg_fitness

    def evaluate_population(self):
        """Avalia toda a população"""
        print("🔍 Avaliando população...", end=" ")
        
        best_in_generation = -np.inf
        best_score_in_generation = 0
        
        for i, individual in enumerate(self.population):
            self.fitness_scores[i] = self.evaluate_fitness(individual, games=1, max_steps=300)
            
            # Atualiza melhor da geração atual
            if self.fitness_scores[i] > best_in_generation:
                best_in_generation = self.fitness_scores[i]
                best_score_in_generation = individual.best_score
        
        # Atualiza melhor indivíduo global
        best_idx = np.argmax(self.fitness_scores)
        current_best_fitness = self.fitness_scores[best_idx]
        
        if current_best_fitness > self.best_fitness:
            self.best_fitness = current_best_fitness
            self.best_individual = self.population[best_idx].copy()
            self.best_generation = len(self.history['best_fitness']) + 1
            print(f"🎯 Novo recorde: {self.best_fitness:.2f} (Score: {best_score_in_generation})")
        else:
            print(f"📈 Melhor atual: {best_in_generation:.2f} (Score: {best_score_in_generation})")
        
        return best_score_in_generation

    def selection(self):
        """Seleção por torneio"""
        selected = []
        
        # Elitismo: mantém os melhores indivíduos
        if self.elitism_count > 0:
            elite_indices = np.argsort(self.fitness_scores)[-self.elitism_count:]
            for idx in elite_indices:
                selected.append(self.population[idx].copy())
        
        # Preenche o resto da população com seleção por torneio
        while len(selected) < self.population_size:
            tournament_indices = random.sample(range(self.population_size), self.tournament_size)
            tournament_fitness = [self.fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(self.population[winner_idx].copy())
        
        return selected

    def crossover(self, parent1, parent2):
        """Cruzamento de um ponto"""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        weights1 = parent1.get_weights()
        weights2 = parent2.get_weights()
        
        # Ponto de cruzamento aleatório
        crossover_point = random.randint(1, len(weights1) - 1)
        
        # Cria filhos combinando os pesos
        child1_weights = np.concatenate([weights1[:crossover_point], weights2[crossover_point:]])
        child2_weights = np.concatenate([weights2[:crossover_point], weights1[crossover_point:]])
        
        child1 = NeuralNetwork()
        child2 = NeuralNetwork()
        child1.set_weights(child1_weights)
        child2.set_weights(child2_weights)
        
        return child1, child2

    def mutate(self, individual):
        """Mutação gaussiana"""
        weights = individual.get_weights()
        
        for i in range(len(weights)):
            if random.random() < self.mutation_rate:
                # Adiciona ruído gaussiano
                weights[i] += random.gauss(0, 0.1)
                # Limita os pesos entre -1 e 1
                weights[i] = np.clip(weights[i], -1, 1)
        
        individual.set_weights(weights)
        return individual

    def calculate_diversity(self):
        """Calcula a diversidade da população"""
        if len(self.population) <= 1:
            return 0.0
        
        try:
            all_weights = np.array([ind.get_weights() for ind in self.population])
            mean_weights = np.mean(all_weights, axis=0)
            
            # Calcula a distância média dos indivíduos em relação à média
            distances = np.sqrt(np.sum((all_weights - mean_weights) ** 2, axis=1))
            return float(np.mean(distances))
        except Exception as e:
            print(f"⚠️  Erro no cálculo de diversidade: {e}")
            return 0.0

    def save_best_model(self, generation, description=""):
        """Salva o melhor modelo atual"""
        if self.best_individual is not None:
            filename = self.model_manager.save_model(
                self.best_individual, 
                generation=generation,
                fitness=self.best_fitness,
                description=description
            )
            return filename
        return None

    def load_population(self, model):
        """Carrega uma população de um modelo"""
        if model:
            # Substitui toda a população por cópias do indivíduo carregado
            self.population = [model.copy() for _ in range(self.population_size)]
            self.best_individual = model.copy()
            self.best_fitness = model.fitness
            print(f"✅ População carregada do modelo com fitness: {model.fitness:.2f}")

    def evolve(self):
        """Executa uma geração do algoritmo genético"""
        # Avalia a população atual
        best_score = self.evaluate_population()
        
        # Atualiza histórico
        current_best = np.max(self.fitness_scores)
        current_avg = np.mean(self.fitness_scores)
        current_diversity = self.calculate_diversity()
        
        self.history['best_fitness'].append(current_best)
        self.history['average_fitness'].append(current_avg)
        self.history['diversity'].append(current_diversity)
        self.history['best_scores'].append(best_score)
        
        # Seleção
        selected = self.selection()
        
        # Cruzamento e mutação
        new_population = []
        
        # Mantém a elite
        new_population.extend(selected[:self.elitism_count])
        
        # Gera o resto da população
        while len(new_population) < self.population_size:
            # Seleciona dois pais aleatórios
            parent1, parent2 = random.sample(selected, 2)
            
            # Cruzamento
            child1, child2 = self.crossover(parent1, parent2)
            
            # Mutação
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)
            
            new_population.extend([child1, child2])
        
        # Garante que a população tenha o tamanho correto
        self.population = new_population[:self.population_size]
        
        return {
            'best_fitness': current_best,
            'average_fitness': current_avg,
            'diversity': current_diversity,
            'best_score': best_score
        }
    
    def stop_training(self):
        """Prepara o algoritmo para parada"""
        print("🛑 Preparando algoritmo para parada...")
        # Qualquer limpeza necessária pode ser feita aqui


# Teste simples
if __name__ == "__main__":
    print("🧪 Teste do Algoritmo Genético...")
    ga = GeneticAlgorithm()
    
    # Testa uma geração
    stats = ga.evolve()
    print(f"📊 Estatísticas da primeira geração:")
    print(f"   Melhor fitness: {stats['best_fitness']:.2f}")
    print(f"   Fitness médio: {stats['average_fitness']:.2f}")
    print(f"   Diversidade: {stats['diversity']:.2f}")
    print(f"   Melhor score: {stats['best_score']}")
    
    # Testa salvamento
    if ga.best_individual:
        ga.save_best_model(1, "Teste do algoritmo genético")