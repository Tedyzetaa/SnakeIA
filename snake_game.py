#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pygame
import numpy as np
import random
import os
import sys

# Adiciona o diretório atual ao path para importar config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config import GAME_CONFIG, COLORS
except ImportError:
    # Configurações padrão caso o config.py não esteja disponível
    GAME_CONFIG = {
        'width': 600,
        'height': 600,
        'grid_size': 20,
        'fps': 60,
        'max_steps_without_food': 100
    }
    
    COLORS = {
        'background': (15, 15, 15),
        'grid': (40, 40, 40),
        'snake_head': (50, 205, 50),
        'snake_body': (34, 139, 34),
        'food': (220, 20, 60),
        'text': (255, 255, 255),
        'wall': (100, 100, 100)
    }


class SnakeGame:
    def __init__(self, render=False):
        self.width = GAME_CONFIG['width']
        self.height = GAME_CONFIG['height']
        self.grid_size = GAME_CONFIG['grid_size']
        self.render = render
        self.max_steps_without_food = GAME_CONFIG['max_steps_without_food']
        
        # Inicialização do Pygame se renderização estiver ativa
        if self.render:
            try:
                pygame.init()
                self.screen = pygame.display.set_mode((self.width, self.height))
                pygame.display.set_caption("Snake AI")
                self.clock = pygame.time.Clock()
                self.font = pygame.font.SysFont('Arial', 20)
                print("✅ Pygame inicializado para renderização")
            except Exception as e:
                print(f"❌ Erro ao inicializar pygame: {e}")
                self.render = False
        
        self.reset()
    
    def reset(self):
        """Reseta o jogo para o estado inicial"""
        self.score = 0
        self.steps = 0
        self.steps_without_food = 0
        
        # Posição inicial da cobra no centro
        center_x = self.width // (2 * self.grid_size)
        center_y = self.height // (2 * self.grid_size)
        self.snake = [(center_x, center_y)]
        
        # Direção inicial
        self.direction = random.choice([(0, -1), (0, 1), (-1, 0), (1, 0)])
        
        # Comida inicial
        self.food = self._spawn_food()
        
        return self._get_state()
    
    def _spawn_food(self):
        """Gera comida em uma posição aleatória que não está na cobra"""
        max_attempts = 100
        for _ in range(max_attempts):
            food = (
                random.randint(1, (self.width // self.grid_size) - 2),
                random.randint(1, (self.height // self.grid_size) - 2)
            )
            if food not in self.snake:
                return food
        # Fallback: retorna uma posição segura
        return (5, 5)
    
    def _get_state(self):
        """Retorna o estado atual do jogo como entrada para a rede neural"""
        try:
            state = []
            head_x, head_y = self.snake[0]
            food_x, food_y = self.food
            
            # 1. Direção da comida (4 valores)
            state.extend([
                float(food_x < head_x),  # Comida à esquerda
                float(food_x > head_x),  # Comida à direita  
                float(food_y < head_y),  # Comida acima
                float(food_y > head_y)   # Comida abaixo
            ])
            
            # 2. Direção atual da cobra (4 valores)
            state.extend([
                float(self.direction == (-1, 0)),  # Esquerda
                float(self.direction == (1, 0)),   # Direita
                float(self.direction == (0, -1)),  # Cima
                float(self.direction == (0, 1))    # Baixo
            ])
            
            # 3. Visão em 8 direções (16 valores: 8 direções × 2 tipos de perigo)
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1),   # Cardeais
                         (-1, -1), (-1, 1), (1, -1), (1, 1)]  # Diagonais
            
            for dx, dy in directions:
                next_x, next_y = head_x + dx, head_y + dy
                
                # Verifica se há parede
                wall = (next_x < 0 or next_x >= self.width // self.grid_size or
                       next_y < 0 or next_y >= self.height // self.grid_size)
                
                # Verifica se há corpo
                body = (next_x, next_y) in self.snake[1:]  # Exclui a cabeça
                
                state.extend([float(wall), float(body)])
            
            # Garante que temos exatamente 24 entradas
            if len(state) != 24:
                # Preenche com zeros se necessário
                state = state[:24] if len(state) > 24 else state + [0.0] * (24 - len(state))
            
            return np.array(state, dtype=np.float32)
            
        except Exception as e:
            print(f"⚠️  Erro no _get_state: {e}")
            # Retorna estado padrão em caso de erro
            return np.zeros(24, dtype=np.float32)
    
    def step(self, action):
        """Executa um passo do jogo baseado na ação da rede neural"""
        self.steps += 1
        self.steps_without_food += 1
        
        # Mapeia ação para direção (0=esquerda, 1=direita, 2=cima, 3=baixo)
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # Valida a ação
        if action < 0 or action >= len(directions):
            action = 0  # Default para esquerda se ação inválida
        
        new_direction = directions[action]
        
        # Previne movimento reverso (virar 180 graus)
        if (new_direction[0] * -1, new_direction[1] * -1) != self.direction:
            self.direction = new_direction
        
        # Move a cobra
        head_x, head_y = self.snake[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
        # Verifica colisão com parede
        if (new_head[0] < 0 or new_head[0] >= self.width // self.grid_size or
            new_head[1] < 0 or new_head[1] >= self.height // self.grid_size):
            return self._get_state(), -10.0, True  # Recompensa negativa e game over
        
        # Verifica colisão com corpo
        if new_head in self.snake:
            return self._get_state(), -10.0, True
        
        # Move a cobra
        self.snake.insert(0, new_head)
        
        # Verifica se comeu a comida
        reward = -0.1  # Penalidade pequena por cada passo
        done = False
        
        if new_head == self.food:
            self.score += 1
            self.steps_without_food = 0
            self.food = self._spawn_food()
            reward = 10.0  # Recompensa por comer
        else:
            self.snake.pop()
        
        # Penalidade por ficar muito tempo sem comer
        if self.steps_without_food > self.max_steps_without_food:
            reward = -5.0
            done = True
        
        return self._get_state(), reward, done
    
    def render_frame(self, generation=None, individual=None, fitness=None):
        """Renderiza o frame atual do jogo"""
        if not self.render:
            return
        
        try:
            self.screen.fill(COLORS['background'])
            
            # Desenha grade
            for x in range(0, self.width, self.grid_size):
                pygame.draw.line(self.screen, COLORS['grid'], (x, 0), (x, self.height), 1)
            for y in range(0, self.height, self.grid_size):
                pygame.draw.line(self.screen, COLORS['grid'], (0, y), (self.width, y), 1)
            
            # Desenha comida
            food_rect = pygame.Rect(
                self.food[0] * self.grid_size,
                self.food[1] * self.grid_size,
                self.grid_size, self.grid_size
            )
            pygame.draw.rect(self.screen, COLORS['food'], food_rect)
            
            # Desenha cobra
            for i, (x, y) in enumerate(self.snake):
                rect = pygame.Rect(
                    x * self.grid_size,
                    y * self.grid_size,
                    self.grid_size, self.grid_size
                )
                if i == 0:  # Cabeça
                    pygame.draw.rect(self.screen, COLORS['snake_head'], rect)
                    # Olhos da cobra para indicar direção
                    eye_size = self.grid_size // 5
                    if self.direction == (1, 0):  # Direita
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.right - eye_size, rect.top + eye_size*2), eye_size)
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.right - eye_size, rect.bottom - eye_size*2), eye_size)
                    elif self.direction == (-1, 0):  # Esquerda
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.left + eye_size, rect.top + eye_size*2), eye_size)
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.left + eye_size, rect.bottom - eye_size*2), eye_size)
                    elif self.direction == (0, -1):  # Cima
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.left + eye_size*2, rect.top + eye_size), eye_size)
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.right - eye_size*2, rect.top + eye_size), eye_size)
                    elif self.direction == (0, 1):  # Baixo
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.left + eye_size*2, rect.bottom - eye_size), eye_size)
                        pygame.draw.circle(self.screen, (0, 0, 0), 
                                         (rect.right - eye_size*2, rect.bottom - eye_size), eye_size)
                else:  # Corpo
                    pygame.draw.rect(self.screen, COLORS['snake_body'], rect)
                    # Detalhes no corpo
                    inner_rect = pygame.Rect(
                        x * self.grid_size + 2,
                        y * self.grid_size + 2,
                        self.grid_size - 4, self.grid_size - 4
                    )
                    pygame.draw.rect(self.screen, (50, 180, 50), inner_rect)
            
            # Desenha informações
            info_texts = []
            if generation is not None:
                info_texts.append(f"Geração: {generation}")
            info_texts.append(f"Score: {self.score}")
            if individual is not None:
                info_texts.append(f"Indivíduo: {individual}")
            if fitness is not None:
                info_texts.append(f"Fitness: {fitness:.2f}")
            
            for i, text in enumerate(info_texts):
                text_surface = self.font.render(text, True, COLORS['text'])
                self.screen.blit(text_surface, (10, 10 + i * 25))
            
            pygame.display.flip()
            self.clock.tick(GAME_CONFIG['fps'])
            
        except Exception as e:
            print(f"⚠️  Erro no render_frame: {e}")
    
    def close(self):
        """Fecha o jogo"""
        if self.render:
            try:
                pygame.quit()
            except:
                pass


# Teste simples se executado diretamente
if __name__ == "__main__":
    print("🧪 Teste do SnakeGame...")
    game = SnakeGame(render=True)
    state = game.reset()
    print(f"Estado inicial: {len(state)} dimensões")
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        # Controle manual para teste
        keys = pygame.key.get_pressed()
        action = 0
        if keys[pygame.K_LEFT]:
            action = 0
        elif keys[pygame.K_RIGHT]:
            action = 1
        elif keys[pygame.K_UP]:
            action = 2
        elif keys[pygame.K_DOWN]:
            action = 3
        
        state, reward, done = game.step(action)
        game.render_frame(generation="TESTE", fitness=game.score)
        
        if done:
            print(f"🎯 Game Over! Score: {game.score}")
            game.reset()
    
    game.close()