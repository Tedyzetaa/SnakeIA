#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt
import numpy as np
import pygame
import os

# Configura o backend do matplotlib para evitar warnings
plt.switch_backend('Agg')  # Usa backend não-interativo
import matplotlib
matplotlib.use('Agg')

class Visualization:
    def __init__(self):
        """Inicializa a visualização dos gráficos"""
        try:
            # Configuração para evitar warnings
            plt.rcParams['figure.max_open_warning'] = 0
            plt.ion()  # Modo interativo
            
            self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
            self.fig.suptitle('Evolução da IA no Jogo da Cobrinha')
            plt.tight_layout()
            
            # Dados para os gráficos
            self.generations = []
            self.best_fitness = []
            self.avg_fitness = []
            self.diversity = []
            
            print("✅ Visualização inicializada com sucesso")
            
        except Exception as e:
            print(f"⚠️  Erro na inicialização da visualização: {e}")
            self.fig = None
    
    def update_plots(self, generation, stats):
        """Atualiza os gráficos com os dados da geração atual"""
        if self.fig is None:
            return
            
        try:
            self.generations.append(generation)
            self.best_fitness.append(stats['best_fitness'])
            self.avg_fitness.append(stats['average_fitness'])
            self.diversity.append(stats['diversity'])
            
            # Limpa os gráficos
            for ax in self.axes.flatten():
                ax.clear()
            
            # Gráfico 1: Evolução do Fitness
            if len(self.generations) > 0:
                self.axes[0, 0].plot(self.generations, self.best_fitness, 'b-', label='Melhor Fitness', linewidth=2)
                self.axes[0, 0].plot(self.generations, self.avg_fitness, 'r-', label='Fitness Médio', linewidth=1, alpha=0.7)
                self.axes[0, 0].set_title('Evolução do Fitness')
                self.axes[0, 0].set_xlabel('Geração')
                self.axes[0, 0].set_ylabel('Fitness')
                self.axes[0, 0].legend()
                self.axes[0, 0].grid(True, alpha=0.3)
            
            # Gráfico 2: Diversidade
            if len(self.generations) > 0:
                self.axes[0, 1].plot(self.generations, self.diversity, 'g-', linewidth=2)
                self.axes[0, 1].set_title('Diversidade da População')
                self.axes[0, 1].set_xlabel('Geração')
                self.axes[0, 1].set_ylabel('Diversidade')
                self.axes[0, 1].grid(True, alpha=0.3)
            
            # Gráfico 3: Histograma CORRIGIDO
            if len(self.best_fitness) > 1:
                # CORREÇÃO: Usar bins separados e cores como lista
                data = [self.best_fitness[-1], self.avg_fitness[-1]]
                colors = ['blue', 'red']  # Lista de cores
                self.axes[1, 0].hist(data, bins=5, alpha=0.7, color=colors, label=['Melhor', 'Médio'])
                self.axes[1, 0].set_title('Distribuição do Fitness Atual')
                self.axes[1, 0].set_xlabel('Fitness')
                self.axes[1, 0].set_ylabel('Frequência')
                self.axes[1, 0].legend()
            
            # Gráfico 4: Progresso do melhor fitness
            if len(self.generations) > 0:
                best_progress = np.maximum.accumulate(self.best_fitness)
                self.axes[1, 1].plot(self.generations, best_progress, 'purple', linewidth=2)
                self.axes[1, 1].set_title('Melhor Fitness (Progresso)')
                self.axes[1, 1].set_xlabel('Geração')
                self.axes[1, 1].set_ylabel('Melhor Fitness')
                self.axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.01)  # Pausa breve para atualizar
            
        except Exception as e:
            print(f"⚠️  Erro ao atualizar gráficos: {e}")
    
    def close(self):
        """Fecha a visualização"""
        try:
            if self.fig is not None:
                plt.ioff()
                plt.close('all')
                print("✅ Visualização fechada")
        except Exception as e:
            print(f"⚠️  Erro ao fechar visualização: {e}")

def demo_best_individual(best_individual, duration=10, speed=10):
    """Demonstra o melhor indivíduo jogando"""
    try:
        from snake_game import SnakeGame
        
        print(f"\n🎮 Iniciando demonstração por {duration} segundos...")
        print(f"⚡ Velocidade: {speed} FPS")
        
        game = SnakeGame(render=True)
        total_score = 0
        games_played = 0
        
        clock = pygame.time.Clock()
        start_time = pygame.time.get_ticks()
        
        while pygame.time.get_ticks() - start_time < duration * 1000:
            state = game.reset()
            steps = 0
            current_game_score = 0
            
            while steps < 500:  # Máximo de passos por jogo
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        game.close()
                        return
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            game.close()
                            return
                
                # Predição da rede neural
                action = best_individual.predict(state)
                state, reward, done = game.step(action)
                
                # Renderização
                game.render_frame(
                    generation="🎯 MELHOR INDIVÍDUO",
                    fitness=getattr(best_individual, 'fitness', 0)
                )
                
                steps += 1
                clock.tick(speed)  # Controla a velocidade
                
                if done:
                    break
            
            total_score += game.score
            games_played += 1
            current_game_score = game.score
            
            print(f"🎯 Jogo {games_played}: Score = {current_game_score}")
        
        if games_played > 0:
            avg_score = total_score / games_played
            print(f"\n📊 Estatísticas da demonstração:")
            print(f"   🎮 Jogos completos: {games_played}")
            print(f"   📈 Pontuação total: {total_score}")
            print(f"   📊 Média por jogo: {avg_score:.2f}")
        
        game.close()
        
    except Exception as e:
        print(f"❌ Erro na demonstração: {e}")
        import traceback
        traceback.print_exc()