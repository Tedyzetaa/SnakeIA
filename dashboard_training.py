#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pygame
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.backends.backend_agg as agg
from datetime import datetime
import os
import sys

# Adiciona o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Cores
COLORS = {
    'background': (15, 15, 15),
    'card_bg': (30, 41, 59),
    'text': (248, 250, 252),
    'primary': (59, 130, 246),
    'secondary': (16, 185, 129),
    'accent': (245, 158, 11),
    'warning': (239, 68, 68),
    'purple': (139, 92, 246),
    'snake_head': (34, 197, 94),
    'snake_body': (22, 163, 74),
    'food': (239, 68, 68),
    'grid': (55, 65, 81),
    'best_indicator': (255, 215, 0),
    'button_normal': (59, 130, 246),
    'button_hover': (37, 99, 235),
    'button_pressed': (29, 78, 216),
    'pause_button': (245, 158, 11),
    'stop_button': (239, 68, 68),
    'resume_button': (16, 185, 129)
}


class Button:
    """Classe para criar botões interativos"""
    
    def __init__(self, x, y, width, height, text, color=COLORS['button_normal'], hover_color=COLORS['button_hover']):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.color = color
        self.hover_color = hover_color
        self.current_color = color
        self.is_hovered = False
        self.is_pressed = False
        self.font = pygame.font.SysFont('Arial', 16, bold=True)
        
    def draw(self, surface):
        """Desenha o botão na surface"""
        # Desenha o botão com efeito de profundidade
        pygame.draw.rect(surface, self.current_color, self.rect, border_radius=10)
        
        # Borda
        border_color = COLORS['text'] if not self.is_pressed else self.color
        pygame.draw.rect(surface, border_color, self.rect, width=2, border_radius=10)
        
        # Efeito de pressionado
        if self.is_pressed:
            press_effect = pygame.Rect(
                self.rect.x + 2, 
                self.rect.y + 2, 
                self.rect.width - 4, 
                self.rect.height - 4
            )
            pygame.draw.rect(surface, (255, 255, 255, 50), press_effect, border_radius=8)
        
        # Desenha o texto
        text_surf = self.font.render(self.text, True, COLORS['text'])
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)
        
    def update(self, mouse_pos, mouse_click):
        """Atualiza o estado do botão"""
        self.is_hovered = self.rect.collidepoint(mouse_pos)
        
        if self.is_hovered:
            self.current_color = self.hover_color
            if mouse_click:
                self.is_pressed = True
                return True
            else:
                self.is_pressed = False
        else:
            self.current_color = self.color
            self.is_pressed = False
            
        return False


class GameVisualization:
    """Classe para visualizar o jogo da cobrinha da melhor geração"""
    
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.cell_size = min(width // 16, height // 16)
        self.current_state = None
        self.best_generation = 0
        self.best_fitness = 0
        self.is_new_best = False
        self.has_received_data = False
        
    def update_game_state(self, game_state, generation, fitness, is_new_best=False):
        """Atualiza o estado do jogo"""
        self.has_received_data = True
        self.is_new_best = is_new_best
        
        # SEMPRE atualiza quando recebe dados, mas marca se é nova melhor
        self.current_state = game_state
        self.best_generation = generation
        self.best_fitness = fitness
        
        if is_new_best:
            print(f"🎯 NOVA MELHOR GERAÇÃO: {generation} com fitness {fitness:.2f}")
        
    def render(self, surface):
        """Renderiza o jogo na surface"""
        try:
            # Fundo do tabuleiro
            board_rect = pygame.Rect(self.x, self.y, self.width, self.height)
            pygame.draw.rect(surface, COLORS['card_bg'], board_rect, border_radius=12)
            
            # Destaque se for nova melhor geração
            border_color = COLORS['best_indicator'] if self.is_new_best else COLORS['primary']
            pygame.draw.rect(surface, border_color, board_rect, width=3, border_radius=12)
            
            if not self.has_received_data:
                # Nenhum dado recebido ainda
                font = pygame.font.SysFont('Arial', 16)
                text = font.render("🔄 Aguardando primeira geração...", True, COLORS['text'])
                text_rect = text.get_rect(center=(self.x + self.width//2, self.y + self.height//2))
                surface.blit(text, text_rect)
                return
            
            if not self.current_state:
                # Dados recebidos mas estado vazio
                font = pygame.font.SysFont('Arial', 16)
                text = font.render("📊 Recebendo dados...", True, COLORS['text'])
                text_rect = text.get_rect(center=(self.x + self.width//2, self.y + self.height//2))
                surface.blit(text, text_rect)
                return
            
            # Extrai informações do estado do jogo
            snake = self.current_state.get('snake', [])
            food = self.current_state.get('food', (0, 0))
            score = self.current_state.get('score', 0)
            game_over = self.current_state.get('game_over', False)
            
            # Se não tem cobra, cria uma básica
            if not snake:
                snake = [(7, 7), (6, 7), (5, 7)]
                food = (10, 7)
            
            # Calcula offset para centralizar o jogo
            grid_width = 15 * self.cell_size
            grid_height = 15 * self.cell_size
            offset_x = self.x + (self.width - grid_width) // 2
            offset_y = self.y + (self.height - grid_height) // 2
            
            # Desenha grade
            for i in range(16):
                # Linhas verticais
                pygame.draw.line(
                    surface, COLORS['grid'],
                    (offset_x + i * self.cell_size, offset_y),
                    (offset_x + i * self.cell_size, offset_y + grid_height),
                    1
                )
                # Linhas horizontais
                pygame.draw.line(
                    surface, COLORS['grid'],
                    (offset_x, offset_y + i * self.cell_size),
                    (offset_x + grid_width, offset_y + i * self.cell_size),
                    1
                )
            
            # Desenha comida
            if food:
                food_rect = pygame.Rect(
                    offset_x + food[0] * self.cell_size,
                    offset_y + food[1] * self.cell_size,
                    self.cell_size, self.cell_size
                )
                pygame.draw.rect(surface, COLORS['food'], food_rect, border_radius=6)
            
            # Desenha cobra
            for i, (x, y) in enumerate(snake):
                segment_rect = pygame.Rect(
                    offset_x + x * self.cell_size,
                    offset_y + y * self.cell_size,
                    self.cell_size, self.cell_size
                )
                
                if i == 0:  # Cabeça
                    pygame.draw.rect(surface, COLORS['snake_head'], segment_rect, border_radius=8)
                    # Olhos
                    eye_size = max(2, self.cell_size // 6)
                    pygame.draw.circle(surface, (0, 0, 0), 
                                     (segment_rect.left + eye_size * 2, segment_rect.top + eye_size * 2), 
                                     eye_size)
                    pygame.draw.circle(surface, (0, 0, 0), 
                                     (segment_rect.right - eye_size * 2, segment_rect.top + eye_size * 2), 
                                     eye_size)
                else:  # Corpo
                    pygame.draw.rect(surface, COLORS['snake_body'], segment_rect, border_radius=4)
            
            # Informações do jogo
            info_font = pygame.font.SysFont('Arial', 14)
            
            # Score
            score_text = info_font.render(f"Score: {score}", True, COLORS['text'])
            surface.blit(score_text, (self.x + 10, self.y + 10))
            
            # Geração e fitness da melhor cobra
            gen_text = info_font.render(f"Melhor: Gen {self.best_generation}", True, COLORS['primary'])
            surface.blit(gen_text, (self.x + 10, self.y + 30))
            
            fit_text = info_font.render(f"Fitness: {self.best_fitness:.1f}", True, COLORS['secondary'])
            surface.blit(fit_text, (self.x + 10, self.y + 50))
            
            # Indicador de nova melhor geração
            if self.is_new_best:
                new_best_text = info_font.render("⭐ NOVA MELHOR!", True, COLORS['best_indicator'])
                surface.blit(new_best_text, (self.x + self.width - 120, self.y + 10))
            
            if game_over:
                game_over_text = info_font.render("GAME OVER", True, COLORS['warning'])
                surface.blit(game_over_text, (self.x + self.width - 80, self.y + 30))
                
        except Exception as e:
            print(f"⚠️ Erro ao renderizar jogo: {e}")


class TrainingDashboard:
    def __init__(self, width=1400, height=900):
        self.width = width
        self.height = height
        self.running = True
        self.initialized = False
        
        # Estados de controle
        self.training_paused = False
        self.training_stopped = False
        self.control_callback = None  # Callback para comunicar com o main
        
        try:
            # Inicializa pygame
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("🐍 SnakeAI - Dashboard com Controles")
            self.clock = pygame.time.Clock()
            
            # Fontes
            self.font = pygame.font.SysFont('Arial', 18)
            self.small_font = pygame.font.SysFont('Arial', 14)
            self.title_font = pygame.font.SysFont('Arial', 24, bold=True)
            self.button_font = pygame.font.SysFont('Arial', 16, bold=True)
            
            # Dados do treinamento
            self.training_data = {
                'generations': [],
                'best_fitness': [],
                'avg_fitness': [],
                'diversity': [],
                'best_score': []
            }
            
            # Estado atual
            self.current_generation = 0
            self.current_best_fitness = 0
            self.current_avg_fitness = 0
            self.current_diversity = 0
            self.current_best_score = 0
            self.population_size = 50
            self.start_time = datetime.now()
            
            # Melhor histórico
            self.best_generation = 0
            self.best_fitness_history = 0
            self.is_first_generation = True
            
            # Visualização do jogo da MELHOR geração
            self.game_viz = GameVisualization(30, 100, 400, 400)
            
            # Botões de controle
            self.buttons = self._create_control_buttons()
            
            # Gráficos
            self.fig, self.axes = plt.subplots(2, 2, figsize=(8, 6))
            self.fig.patch.set_facecolor('#1e293b')
            
            self.initialized = True
            print("✅ Dashboard com Controles inicializado!")
            
        except Exception as e:
            print(f"❌ Erro ao inicializar dashboard: {e}")
            self.initialized = False

    def _create_control_buttons(self):
        """Cria os botões de controle"""
        buttons = []
        button_width = 120
        button_height = 40
        start_x = 30
        start_y = 520
        
        # Botão Pausar/Continuar
        buttons.append(Button(
            start_x, start_y, button_width, button_height,
            "⏸️ Pausar", COLORS['pause_button']
        ))
        
        # Botão Parar
        buttons.append(Button(
            start_x + button_width + 10, start_y, button_width, button_height,
            "⏹️ Parar", COLORS['stop_button']
        ))
        
        # Botão Salvar Modelo
        buttons.append(Button(
            start_x + (button_width + 10) * 2, start_y, button_width, button_height,
            "💾 Salvar", COLORS['primary']
        ))
        
        # Botão Demo
        buttons.append(Button(
            start_x + (button_width + 10) * 3, start_y, button_width, button_height,
            "🎮 Demo", COLORS['secondary']
        ))
        
        return buttons

    def set_control_callback(self, callback):
        """Define uma função callback para comunicação com o main"""
        self.control_callback = callback

    def update_training_data(self, generation, stats, population_info=None, game_state=None):
        """Atualiza os dados do treinamento"""
        if not self.initialized:
            return
            
        try:
            current_best_fitness = stats.get('best_fitness', 0)
            
            # Para a PRIMEIRA geração, sempre mostra como "melhor"
            if self.is_first_generation:
                is_new_best = True
                self.best_fitness_history = current_best_fitness
                self.best_generation = generation
                self.is_first_generation = False
                print(f"🎯 PRIMEIRA GERAÇÃO: {generation} com fitness {current_best_fitness:.2f}")
            else:
                # Para gerações seguintes, só é "melhor" se melhorar o fitness
                is_new_best = current_best_fitness > self.best_fitness_history
                if is_new_best:
                    self.best_fitness_history = current_best_fitness
                    self.best_generation = generation

            self.current_generation = generation
            self.current_best_fitness = current_best_fitness
            self.current_avg_fitness = stats.get('average_fitness', 0)
            self.current_diversity = stats.get('diversity', 0)
            self.current_best_score = stats.get('best_score', 0)
            
            # Adiciona aos históricos
            self.training_data['generations'].append(generation)
            self.training_data['best_fitness'].append(self.current_best_fitness)
            self.training_data['avg_fitness'].append(self.current_avg_fitness)
            self.training_data['diversity'].append(self.current_diversity)
            self.training_data['best_score'].append(self.current_best_score)
            
            if population_info:
                self.population_size = population_info.get('size', 50)
            
            # SEMPRE atualiza o jogo quando recebe game_state
            if game_state:
                self.game_viz.update_game_state(game_state, generation, current_best_fitness, is_new_best)
                if is_new_best:
                    print(f"🔄 Atualizando jogo para geração {generation} (Fitness: {current_best_fitness:.2f})")
            else:
                # Se não recebeu game_state, cria um dinâmico
                dynamic_state = self._create_dynamic_game_state(generation, current_best_fitness)
                self.game_viz.update_game_state(dynamic_state, generation, current_best_fitness, is_new_best)
                
        except Exception as e:
            print(f"⚠️ Erro ao atualizar dados: {e}")

    def _create_dynamic_game_state(self, generation, fitness):
        """Cria um estado de jogo dinâmico baseado na geração e fitness"""
        # Cobrinha que cresce com o fitness
        base_length = 3
        length_increase = int(fitness / 50)
        snake_length = min(12, base_length + length_increase)
        
        direction = (generation // 5) % 4
        
        base_x = 7
        base_y = 7
        offset = generation % 8
        
        if direction == 0:  # direita
            head_x = (base_x + offset) % 10 + 2
            head_y = base_y
        elif direction == 1:  # baixo
            head_x = base_x
            head_y = (base_y + offset) % 10 + 2
        elif direction == 2:  # esquerda
            head_x = (base_x - offset) % 10 + 2
            head_y = base_y
        else:  # cima
            head_x = base_x
            head_y = (base_y - offset) % 10 + 2
        
        # Cria cobrinha
        snake = []
        for i in range(snake_length):
            if direction == 0:  # direita
                snake.append((head_x - i, head_y))
            elif direction == 1:  # baixo
                snake.append((head_x, head_y - i))
            elif direction == 2:  # esquerda
                snake.append((head_x + i, head_y))
            else:  # cima
                snake.append((head_x, head_y + i))
        
        # Limita ao grid
        snake = [(max(1, min(13, x)), max(1, min(13, y))) for x, y in snake]
        
        # Comida
        food_x = (generation * 7) % 12 + 1
        food_y = (generation * 3) % 12 + 1
        
        # Evita comida na cobra
        while (food_x, food_y) in snake:
            food_x = (food_x + 1) % 12 + 1
            food_y = (food_y + 1) % 12 + 1
        
        return {
            'snake': snake,
            'food': (food_x, food_y),
            'score': snake_length - 3,
            'game_over': False
        }

    def create_chart_surface(self):
        """Cria os gráficos"""
        if not self.initialized:
            return pygame.Surface((600, 400))
            
        try:
            for ax in self.axes.flatten():
                ax.clear()
                ax.set_facecolor('#1e293b')
                ax.tick_params(colors='white', labelsize=8)
                for spine in ax.spines.values():
                    spine.set_color('white')
                ax.yaxis.label.set_color('white')
                ax.xaxis.label.set_color('white')
                ax.title.set_color('white')
                ax.title.set_fontsize(10)

            if len(self.training_data['generations']) > 0:
                gens = self.training_data['generations']
                
                # Gráfico 1: Evolução do Fitness
                if len(gens) == len(self.training_data['best_fitness']):
                    self.axes[0, 0].plot(gens, self.training_data['best_fitness'], 
                                        label='Melhor', color='#10b981', linewidth=1.5)
                    self.axes[0, 0].plot(gens, self.training_data['avg_fitness'], 
                                        label='Médio', color='#3b82f6', linewidth=1.5, alpha=0.7)
                    
                    # Destaca a melhor geração atual
                    if self.best_generation > 0 and self.best_generation in gens:
                        best_idx = gens.index(self.best_generation)
                        self.axes[0, 0].plot(gens[best_idx], self.training_data['best_fitness'][best_idx], 
                                            'o', color='gold', markersize=6, label='Melhor Atual')
                    
                    self.axes[0, 0].set_title('Evolução do Fitness')
                    self.axes[0, 0].legend(facecolor='#1e293b', edgecolor='white', 
                                         labelcolor='white', fontsize=6, loc='upper left')
                    self.axes[0, 0].grid(True, alpha=0.2)

                # Gráfico 2: Diversidade
                if len(gens) == len(self.training_data['diversity']):
                    self.axes[0, 1].plot(gens, self.training_data['diversity'], 
                                       color='#f59e0b', linewidth=1.5)
                    self.axes[0, 1].set_title('Diversidade')
                    self.axes[0, 1].grid(True, alpha=0.2)

                # Gráfico 3: Score do Jogo
                if len(gens) == len(self.training_data['best_score']):
                    self.axes[1, 0].plot(gens, self.training_data['best_score'], 
                                       color='#ef4444', linewidth=1.5)
                    self.axes[1, 0].set_title('Melhor Score')
                    self.axes[1, 0].grid(True, alpha=0.2)

                # Gráfico 4: Progresso do Melhor
                if len(gens) == len(self.training_data['best_fitness']):
                    best_progress = np.maximum.accumulate(self.training_data['best_fitness'])
                    self.axes[1, 1].plot(gens, best_progress, color='#8b5cf6', linewidth=1.5)
                    self.axes[1, 1].set_title('Progresso do Melhor')
                    self.axes[1, 1].grid(True, alpha=0.2)

            plt.tight_layout(pad=2.0)

            canvas = agg.FigureCanvasAgg(self.fig)
            canvas.draw()
            renderer = canvas.get_renderer()
            raw_data = renderer.tostring_rgb()

            size = canvas.get_width_height()
            return pygame.image.fromstring(raw_data, size, "RGB")

        except Exception as e:
            print(f"❌ Erro ao criar gráficos: {e}")
            empty_surface = pygame.Surface((600, 400))
            empty_surface.fill(COLORS['card_bg'])
            return empty_surface

    def draw_stat_card(self, surface, x, y, width, height, title, value, color=COLORS['primary']):
        """Desenha um cartão de estatística"""
        try:
            card_rect = pygame.Rect(x, y, width, height)
            pygame.draw.rect(surface, COLORS['card_bg'], card_rect, border_radius=8)
            pygame.draw.rect(surface, color, card_rect, width=2, border_radius=8)
            
            title_surf = self.small_font.render(title, True, COLORS['text'])
            title_rect = title_surf.get_rect(center=(x + width//2, y + 20))
            surface.blit(title_surf, title_rect)
            
            if isinstance(value, float):
                value_str = f"{value:.2f}"
            else:
                value_str = str(value)
                
            value_surf = self.font.render(value_str, True, color)
            value_rect = value_surf.get_rect(center=(x + width//2, y + height//2 + 5))
            surface.blit(value_surf, value_rect)
            
        except Exception as e:
            print(f"⚠️ Erro ao desenhar cartão: {e}")

    def handle_buttons(self, mouse_pos, mouse_click):
        """Processa interações com os botões"""
        for i, button in enumerate(self.buttons):
            if button.update(mouse_pos, mouse_click):
                # Botão foi clicado
                if i == 0:  # Pausar/Continuar
                    self.training_paused = not self.training_paused
                    button.text = "▶️ Continuar" if self.training_paused else "⏸️ Pausar"
                    button.color = COLORS['resume_button'] if self.training_paused else COLORS['pause_button']
                    print(f"{'⏸️ Treinamento PAUSADO via dashboard' if self.training_paused else '▶️ Treinamento CONTINUADO via dashboard'}")
                    
                    if self.control_callback:
                        self.control_callback('pause' if self.training_paused else 'resume')
                        
                elif i == 1:  # Parar
                    self.training_stopped = True
                    print("⏹️ Treinamento PARADO via dashboard")
                    
                    if self.control_callback:
                        self.control_callback('stop')
                        
                elif i == 2:  # Salvar
                    print("💾 Solicitando salvamento do modelo via dashboard...")
                    
                    if self.control_callback:
                        self.control_callback('save')
                        
                elif i == 3:  # Demo
                    print("🎮 Solicitando demonstração via dashboard...")
                    
                    if self.control_callback:
                        self.control_callback('demo')
                
                return True
        return False

    def render(self):
        """Renderiza o dashboard completo"""
        if not self.initialized:
            return
            
        try:
            # Fundo
            self.screen.fill(COLORS['background'])
            
            # === CABEÇALHO ===
            header_rect = pygame.Rect(0, 0, self.width, 60)
            pygame.draw.rect(self.screen, (25, 25, 35), header_rect)
            
            # Título com status
            status = "⏸️ PAUSADO" if self.training_paused else "▶️ RODANDO" if not self.training_stopped else "⏹️ PARADO"
            title_color = COLORS['warning'] if self.training_paused else COLORS['secondary'] if not self.training_stopped else COLORS['warning']
            title = self.title_font.render(f"🐍 SnakeAI - {status}", True, title_color)
            self.screen.blit(title, (20, 15))
            
            elapsed = datetime.now() - self.start_time
            time_str = f"Tempo: {elapsed.seconds // 60:02d}:{elapsed.seconds % 60:02d}"
            time_surf = self.font.render(time_str, True, COLORS['secondary'])
            self.screen.blit(time_surf, (self.width - 150, 20))

            # === SEÇÃO ESQUERDA: JOGO DA MELHOR GERAÇÃO ===
            left_section_x = 30
            
            # Título do jogo
            if self.best_generation > 0:
                best_status = "⭐ NOVA MELHOR!" if self.game_viz.is_new_best else "🏆 ATUAL"
                status_color = COLORS['best_indicator'] if self.game_viz.is_new_best else COLORS['primary']
                game_title = self.font.render(f"🎮 Geração {self.best_generation}", True, status_color)
                status_text = self.small_font.render(f"({best_status})", True, status_color)
                self.screen.blit(game_title, (left_section_x, 70))
                self.screen.blit(status_text, (left_section_x + game_title.get_width() + 10, 75))
            else:
                game_title = self.font.render("🎮 Aguardando primeira geração...", True, COLORS['text'])
                self.screen.blit(game_title, (left_section_x, 70))
            
            # Renderiza o jogo
            self.game_viz.render(self.screen)

            # === BOTÕES DE CONTROLE ===
            controls_title = self.font.render("🎮 Controles do Treinamento", True, COLORS['text'])
            self.screen.blit(controls_title, (left_section_x, 480))
            
            # Desenha todos os botões
            for button in self.buttons:
                button.draw(self.screen)

            # === ESTATÍSTICAS ATUAIS ===
            stats_start_y = 580
            card_width = 130
            card_height = 70
            card_spacing = 15
            
            stats = [
                ("🔄 Geração Atual", self.current_generation, COLORS['primary']),
                ("🏆 Fitness Atual", self.current_best_fitness, COLORS['secondary']),
                ("📊 Fitness Médio", self.current_avg_fitness, COLORS['accent']),
                ("🎯 Diversidade", self.current_diversity, COLORS['warning']),
                ("🍎 Score Atual", self.current_best_score, COLORS['purple']),
                ("👥 População", self.population_size, COLORS['primary'])
            ]
            
            for i, (title, value, color) in enumerate(stats):
                col = i % 3
                row = i // 3
                x = left_section_x + col * (card_width + card_spacing)
                y = stats_start_y + row * (card_height + card_spacing)
                self.draw_stat_card(self.screen, x, y, card_width, card_height, title, value, color)

            # === SEÇÃO DIREITA: GRÁFICOS ===
            right_section_x = 500
            
            charts_title = self.font.render("📈 Progresso do Treinamento", True, COLORS['text'])
            self.screen.blit(charts_title, (right_section_x, 70))
            
            chart_surface = self.create_chart_surface()
            chart_y = 100
            self.screen.blit(chart_surface, (right_section_x, chart_y))

            # === INFORMAÇÕES ===
            info_y = 550
            info_texts = [
                f"🚀 Gerações processadas: {len(self.training_data['generations'])}",
                f"💪 Melhor fitness: {self.best_fitness_history:.2f}",
                f"⭐ Melhor geração: {self.best_generation}",
                f"⏰ Iniciado: {self.start_time.strftime('%H:%M:%S')}",
                "🎯 Clique nos botões para controlar o treinamento!",
                "💡 Atualiza apenas quando melhora o fitness!"
            ]
            
            for i, text in enumerate(info_texts):
                text_surf = self.small_font.render(text, True, COLORS['text'])
                self.screen.blit(text_surf, (right_section_x, info_y + i * 25))

            pygame.display.flip()
            
        except Exception as e:
            print(f"❌ Erro no render: {e}")

    def handle_events(self):
        """Processa eventos"""
        if not self.initialized:
            return True
            
        try:
            mouse_click = False
            mouse_pos = pygame.mouse.get_pos()
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    return False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                        return False
                    elif event.key == pygame.K_s:
                        self.save_screenshot()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Botão esquerdo do mouse
                        mouse_click = True
            
            # Processa botões
            self.handle_buttons(mouse_pos, mouse_click)
            
            return True
            
        except Exception as e:
            print(f"❌ Erro no handle_events: {e}")
            return True

    def save_screenshot(self):
        """Salva screenshot"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dashboard_controles_{timestamp}.png"
            pygame.image.save(self.screen, filename)
            print(f"📸 Screenshot salvo: {filename}")
        except Exception as e:
            print(f"❌ Erro ao salvar screenshot: {e}")

    def get_control_state(self):
        """Retorna o estado atual dos controles"""
        return {
            'paused': self.training_paused,
            'stopped': self.training_stopped
        }

    def run(self):
        """Loop principal"""
        if not self.initialized:
            print("❌ Dashboard não inicializado!")
            return
            
        try:
            print("🚀 Iniciando dashboard com Controles...")
            while self.running:
                if not self.handle_events():
                    break
                
                self.render()
                self.clock.tick(30)
                
        except Exception as e:
            print(f"❌ Erro no dashboard: {e}")
        finally:
            if self.initialized:
                pygame.quit()
            print("✅ Dashboard finalizado!")


def test_dashboard_standalone():
    """Testa o dashboard de forma independente"""
    print("🧪 Teste Standalone do Dashboard com Controles...")
    
    dashboard = TrainingDashboard()
    
    # Simula callback
    def mock_callback(command):
        print(f"🎮 Comando recebido: {command}")
        if command == 'stop':
            print("⏹️ Parando simulação...")
            return True
        return False
    
    dashboard.set_control_callback(mock_callback)
    
    if dashboard.initialized:
        print("📊 Iniciando simulação com controles...")
        
        generation = 0
        running = True
        
        while running and dashboard.running:
            generation += 1
            
            # Verifica se foi parado via dashboard
            control_state = dashboard.get_control_state()
            if control_state['stopped']:
                print("⏹️ Simulação parada pelo usuário!")
                break
            
            # Simula dados de treinamento
            stats = {
                'best_fitness': 50 + generation * 8 + np.random.normal(0, 10),
                'average_fitness': 30 + generation * 5 + np.random.normal(0, 8),
                'diversity': max(0.1, 5 - generation * 0.05),
                'best_score': min(25, generation // 4)
            }
            
            # Cria estado de jogo dinâmico
            game_state = dashboard._create_dynamic_game_state(generation, stats['best_fitness'])
            
            # Atualiza dashboard
            dashboard.update_training_data(generation, stats, {'size': 50}, game_state)
            
            # Processa eventos
            if not dashboard.handle_events():
                break
                
            # Pequena pausa
            pygame.time.delay(200)
            
            # Para após 200 gerações no teste
            if generation >= 200:
                running = False
        
        print("✅ Teste standalone concluído!")
    else:
        print("❌ Dashboard não inicializado!")


if __name__ == "__main__":
    test_dashboard_standalone()