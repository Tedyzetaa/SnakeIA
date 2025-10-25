#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Snake AI com Algoritmo Genético - Treinamento Contínuo
Versão Windows
"""

import os
import sys
import time
import threading
import argparse
import msvcrt  # Para Windows - substitui termios

# Configuração inicial para evitar problemas de display
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo

try:
    import pygame
    import numpy as np
    import matplotlib.pyplot as plt
except ImportError as e:
    print(f"Erro de importação: {e}")
    print("Instale as dependências com: conda install -c conda-forge pygame numpy matplotlib")
    sys.exit(1)

# Adiciona o diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Importações locais
try:
    from genetic_algorithm import GeneticAlgorithm
    from visualization import Visualization, demo_best_individual
    from model_manager import ModelManager
    from config import GENETIC_CONFIG
except ImportError as e:
    print(f"Erro ao importar módulos locais: {e}")
    print("Certifique-se de que todos os arquivos estão no diretório:")
    required_files = [
        'genetic_algorithm.py', 'visualization.py', 'model_manager.py',
        'config.py', 'snake_game.py', 'neural_network.py'
    ]
    for file in required_files:
        print(f"  - {file}")
    sys.exit(1)


class TrainingController:
    """Controla o treinamento contínuo"""
    def __init__(self):
        self.is_training = False
        self.should_stop = False
        self.current_generation = 0
        self.best_fitness = 0.0
        self.training_thread = None


def setup_environment():
    """Configura o ambiente para melhor performance"""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    
    pygame.init()
    pygame.mixer.quit()


def print_banner():
    """Imprime banner do programa"""
    print("\n" + "="*70)
    print("           SNAKE AI - TREINAMENTO CONTÍNUO")
    print("="*70)
    print(" Comandos durante o treinamento:")
    print("   [S] - Parar treinamento")
    print("   [D] - Demonstrar melhor indivíduo atual")
    print("   [P] - Pausar/Continuar treinamento")
    print("   [I] - Mostrar informações atuais")
    print("   [Q] - Sair do programa")
    print("="*70)


def print_training_commands():
    """Imprime comandos disponíveis durante o treinamento"""
    print("\n🎮 Comandos do Treinamento:")
    print("   S - 🛑 Parar treinamento")
    print("   D - 🎮 Demonstrar melhor indivíduo")
    print("   P - ⏸️  Pausar/Continuar")
    print("   I - 📊 Informações atuais")
    print("   Q - ❌ Sair do programa")


def continuous_training(controller, args):
    """Executa o treinamento contínuo em uma thread separada"""
    try:
        print("🎯 Inicializando algoritmo genético...")
        ga = GeneticAlgorithm()
        ga.population_size = args.population
        ga.generations = 1000000  # Número muito alto para treinamento contínuo
        
        # Carrega último modelo se especificado
        if args.continue_training:
            model_manager = ModelManager()
            best_model = model_manager.load_best_model()
            if best_model:
                ga.load_population(best_model)
                print(f"🔄 Continuando do modelo com fitness: {best_model.fitness:.2f}")
        
        # Inicializa visualização
        viz = None
        if not args.no_viz:
            try:
                viz = Visualization()
                print("📊 Visualização ativada")
            except Exception as e:
                print(f"⚠️  Visualização desativada: {e}")
                args.no_viz = True
        
        generation = 0
        last_save_generation = 0
        last_demo_generation = 0
        start_time = time.time()
        
        print("🚀 Iniciando treinamento contínuo...")
        print_training_commands()
        
        while not controller.should_stop and controller.is_training:
            generation += 1
            controller.current_generation = generation
            
            # Executa uma geração
            stats = ga.evolve()
            controller.best_fitness = stats['best_fitness']
            
            # Atualiza display
            print(f"📊 Gen {generation:05d} | "
                  f"Melhor: {stats['best_fitness']:7.2f} | "
                  f"Médio: {stats['average_fitness']:7.2f} | "
                  f"Div: {stats['diversity']:5.2f}")
            
            # Atualiza visualização
            if viz is not None:
                viz.update_plots(generation, stats)
            
            # Salva automaticamente a cada X gerações
            if generation - last_save_generation >= args.auto_save:
                filename = ga.save_best_model(generation, f"Auto-save geração {generation}")
                if filename:
                    print(f"💾 Modelo salvo: {os.path.basename(filename)}")
                last_save_generation = generation
            
            # Demonstração automática a cada Y gerações
            if args.auto_demo > 0 and generation - last_demo_generation >= args.auto_demo:
                if ga.best_individual and not args.no_viz:
                    print("🎮 Demonstração automática...")
                    demo_best_individual(ga.best_individual, duration=3, speed=15)
                last_demo_generation = generation
            
            # Pequena pausa para não sobrecarregar
            time.sleep(0.01)
        
        # Treinamento finalizado
        training_time = time.time() - start_time
        
        if controller.should_stop:
            print(f"\n🛑 Treinamento interrompido na geração {generation}")
        else:
            print(f"\n✅ Treinamento concluído na geração {generation}")
        
        print(f"⏱️  Tempo total: {training_time:.2f} segundos")
        print(f"🎯 Melhor fitness: {controller.best_fitness:.2f}")
        
        # Salva modelo final
        if ga.best_individual:
            final_filename = ga.save_best_model(generation, "Modelo final")
            if final_filename:
                print(f"💾 Modelo final salvo: {os.path.basename(final_filename)}")
        
        # Demonstração final
        if ga.best_individual and not args.no_viz:
            print("\n🎮 Demonstração final...")
            demo_best_individual(ga.best_individual, duration=10, speed=10)
        
        # Fecha recursos
        if viz is not None:
            viz.close()
        
        pygame.quit()
        
    except Exception as e:
        print(f"\n❌ Erro no treinamento: {e}")
        import traceback
        traceback.print_exc()
        controller.is_training = False


def start_training(controller, args):
    """Inicia o treinamento em uma thread separada"""
    if controller.is_training:
        print("⚠️  Treinamento já está em andamento!")
        return
    
    controller.is_training = True
    controller.should_stop = False
    
    controller.training_thread = threading.Thread(
        target=continuous_training, 
        args=(controller, args),
        daemon=True
    )
    controller.training_thread.start()
    
    print("🚀 Treinamento iniciado!")


def stop_training(controller):
    """Para o treinamento"""
    if not controller.is_training:
        print("⚠️  Nenhum treinamento em andamento!")
        return
    
    controller.should_stop = True
    print("🛑 Parando treinamento...")
    
    # Espera a thread terminar
    if controller.training_thread and controller.training_thread.is_alive():
        controller.training_thread.join(timeout=5.0)
    
    controller.is_training = False
    print("✅ Treinamento parado!")


def show_training_info(controller):
    """Mostra informações do treinamento atual"""
    if controller.is_training:
        print(f"\n📊 Informações do Treinamento:")
        print(f"   🎯 Geração: {controller.current_generation}")
        print(f"   🏆 Melhor Fitness: {controller.best_fitness:.2f}")
        print(f"   🔄 Status: {'Rodando' if controller.is_training else 'Parado'}")
    else:
        print("⚠️  Nenhum treinamento em andamento!")


def demo_current_best():
    """Demonstra o melhor modelo salvo atual"""
    model_manager = ModelManager()
    best_model = model_manager.load_best_model()
    if best_model:
        model_manager.print_model_info(best_model)
        duration = input("⏱️  Duração da demonstração em segundos (padrão 15): ").strip()
        duration = int(duration) if duration else 15
        demo_best_individual(best_model, duration=duration, speed=10)
    else:
        print("❌ Nenhum modelo salvo encontrado!")


def handle_user_input(controller, args):
    """Processa entrada do usuário durante o treinamento - VERSÃO WINDOWS"""
    print("\n🎮 Pressione qualquer tecla para ver comandos...")
    
    try:
        while controller.is_training:
            # Verifica se há entrada disponível (não-bloqueante)
            if msvcrt.kbhit():
                key = msvcrt.getch().decode('utf-8').lower()
                
                if key == 's':  # Stop
                    print("\n🛑 Comando de parar recebido...")
                    stop_training(controller)
                    break
                    
                elif key == 'd':  # Demo
                    print("\n🎮 Comando de demonstração recebido...")
                    # Para brevemente para demonstração
                    was_training = controller.is_training
                    controller.is_training = False
                    
                    demo_current_best()
                    
                    if was_training:
                        controller.is_training = True
                        print("🔄 Retomando treinamento...")
                    
                elif key == 'p':  # Pause
                    if controller.is_training:
                        print("\n⏸️  Treinamento pausado. Pressione P para continuar...")
                        controller.is_training = False
                    else:
                        print("\n▶️  Retomando treinamento...")
                        controller.is_training = True
                        
                elif key == 'i':  # Info
                    show_training_info(controller)
                    print_training_commands()
                    
                elif key == 'q':  # Quit
                    print("\n❌ Saindo do programa...")
                    stop_training(controller)
                    return True  # Indica para sair do programa
                    
                elif key == 'h':  # Help
                    print_training_commands()
                    
                else:
                    # Mostra comandos se pressionar qualquer outra tecla
                    print_training_commands()
            
            # Pequena pausa para não sobrecarregar a CPU
            time.sleep(0.1)
                    
    except Exception as e:
        print(f"❌ Erro no handler de input: {e}")
    
    return False


def main_continuous_training(args):
    """Função principal de treinamento contínuo"""
    controller = TrainingController()
    
    print_banner()
    print(f"\n⚙️  Configuração:")
    print(f"   👥 População: {args.population}")
    print(f"   👀 Visualização: {'❌ Desativada' if args.no_viz else '✅ Ativada'}")
    print(f"   💾 Auto-save: A cada {args.auto_save} gerações")
    print(f"   🎮 Auto-demo: {'❌ Desativada' if args.auto_demo == 0 else f'A cada {args.auto_demo} gerações'}")
    print(f"   🔄 Continuar: {'✅ Sim' if args.continue_training else '❌ Não'}")
    
    setup_environment()
    
    # Inicia o treinamento
    start_training(controller, args)
    
    # Processa entrada do usuário
    should_exit = handle_user_input(controller, args)
    
    if not should_exit:
        # Volta ao menu principal
        print("\n🎯 Retornando ao menu principal...")
        return False
    
    return True


def list_saved_models():
    """Lista todos os modelos salvos"""
    model_manager = ModelManager()
    models = model_manager.list_saved_models()
    
    if not models:
        print("📭 Nenhum modelo salvo encontrado.")
        return
    
    print(f"\n{'='*100}")
    print(f"{'📁 MODELOS SALVOS':^100}")
    print(f"{'='*100}")
    print(f"{'#':<3} {'🏗️ Arquitetura':<15} {'📈 Geração':<10} {'🎯 Fitness':<12} {'📝 Descrição':<25} {'💾 Arquivo':<20}")
    print(f"{'-'*100}")
    
    for i, model in enumerate(models, 1):
        print(f"{i:<3} {model['architecture']:<15} {model['generation']:<10} "
              f"{model['fitness']:<12.2f} {model['description'][:23]:<25} "
              f"{os.path.basename(model['filename'])[:18]:<20}")
    print(f"{'='*100}")


def test_specific_model():
    """Testa um modelo específico"""
    model_manager = ModelManager()
    models = model_manager.list_saved_models()
    
    if not models:
        print("❌ Nenhum modelo salvo encontrado.")
        return
    
    list_saved_models()
    
    try:
        choice = input("\n🎯 Escolha o número do modelo para testar (0 para cancelar): ").strip()
        if choice == '0':
            return
        
        choice = int(choice)
        if 1 <= choice <= len(models):
            selected_model = models[choice - 1]
            from neural_network import NeuralNetwork
            nn = NeuralNetwork.load(selected_model['filename'])
            
            if nn:
                print(f"\n🔍 Testando modelo: {os.path.basename(selected_model['filename'])}")
                model_manager.print_model_info(nn)
                
                duration_input = input("⏱️  Duração da demonstração em segundos (padrão 15): ").strip()
                duration = int(duration_input) if duration_input else 15
                
                demo_best_individual(nn, duration=duration, speed=10)
        else:
            print("❌ Escolha inválida.")
    except (ValueError, IndexError):
        print("❌ Entrada inválida.")
    except Exception as e:
        print(f"❌ Erro ao testar modelo: {e}")


def export_best_model():
    """Exporta o melhor modelo em vários formatos"""
    from model_manager import ModelManager
    from neural_network import NeuralNetwork
    
    model_manager = ModelManager()
    best_model = model_manager.load_best_model()
    
    if not best_model:
        print("❌ Nenhum modelo salvo encontrado para exportação!")
        return
    
    print("\n📤 EXPORTAÇÃO DE MODELO TREINADO")
    print("="*40)
    model_manager.print_model_info(best_model)
    
    print("\n🎯 Formatos de exportação disponíveis:")
    print("1. JSON (para web/outras linguagens)")
    print("2. NumPy (para Python)")
    print("3. Binário + C++ (para C++/embedded)")
    print("4. Módulo Python (pronto para uso)")
    print("5. TODOS os formatos")
    
    try:
        choice = input("\n🎯 Escolha o formato (1-5): ").strip()
        format_map = {
            '1': 'json',
            '2': 'numpy', 
            '3': 'binary',
            '4': 'python',
            '5': 'all'
        }
        
        if choice in format_map:
            export_format = format_map[choice]
            
            # Opção de nome personalizado
            custom_name = input("💾 Nome personalizado (Enter para automático): ").strip()
            filename = custom_name if custom_name else None
            
            print(f"\n📤 Exportando em formato {export_format.upper()}...")
            exported_files = model_manager.export_model(best_model, export_format, filename)
            
            if exported_files:
                print(f"✅ Exportação concluída com sucesso!")
                print(f"📁 Arquivos criados em: exported_models/")
            else:
                print("❌ Falha na exportação!")
                
        else:
            print("❌ Opção inválida!")
            
    except Exception as e:
        print(f"❌ Erro na exportação: {e}")


def advanced_settings():
    """Configurações avançadas"""
    print("\n" + "="*50)
    print("           ⚙️  CONFIGURAÇÕES AVANÇADAS")
    print("="*50)
    print("1. 🧹 Limpar todos os modelos salvos")
    print("2. 📊 Estatísticas do ambiente")
    print("3. 🔙 Voltar")
    print("="*50)
    
    choice = input("\nEscolha uma opção: ").strip()
    
    if choice == '1':
        confirm = input("⚠️  Tem certeza que deseja limpar TODOS os modelos salvos? (s/N): ").strip().lower()
        if confirm == 's':
            model_manager = ModelManager()
            models = model_manager.list_saved_models()
            for model in models:
                try:
                    os.remove(model['filename'])
                    metadata_file = model['filename'].replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                    if os.path.exists(metadata_file):
                        os.remove(metadata_file)
                    print(f"🗑️  Removido: {os.path.basename(model['filename'])}")
                except Exception as e:
                    print(f"⚠️  Erro ao remover {model['filename']}: {e}")
            print("✅ Limpeza concluída!")
            
    elif choice == '2':
        print("\n📊 ESTATÍSTICAS DO AMBIENTE:")
        print(f"  Python: {sys.version}")
        print(f"  Pygame: {pygame.version.ver}")
        print(f"  Numpy: {np.__version__}")
        print(f"  Matplotlib: {matplotlib.__version__}")
        print(f"  Diretório: {os.getcwd()}")
        
        # Verifica modelos salvos
        model_manager = ModelManager()
        models = model_manager.list_saved_models()
        print(f"  Modelos salvos: {len(models)}")
        
        if models:
            best_model = max(models, key=lambda x: x['fitness'])
            print(f"  Melhor fitness: {best_model['fitness']:.2f}")


def print_menu():
    """Imprime o menu de opções"""
    print("\n" + "="*60)
    print("            MENU PRINCIPAL - TREINAMENTO CONTÍNUO")
    print("="*60)
    print("1. 🎯 Iniciar treinamento contínuo (NOVO)")
    print("2. 🔄 Continuar treinamento do último modelo")
    print("3. 🎮 Demonstrar melhor modelo salvo")
    print("4. 📊 Listar modelos salvos")
    print("5. 🔍 Testar modelo específico")
    print("6. 📤 EXPORTAR melhor modelo treinado")
    print("7. ⚙️  Configurações avançadas")
    print("8. ❌ Sair")
    print("="*60)


def main():
    """Função principal com menu interativo"""
    # Verifica dependências
    try:
        import pygame
        import numpy as np
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"❌ Dependências não encontradas: {e}")
        print("📦 Instale com: conda install -c conda-forge pygame numpy matplotlib")
        return
    
    # Configurações padrão
    class Args:
        population = 50
        no_viz = False
        auto_save = 10
        auto_demo = 50  # Demonstração automática a cada 50 gerações
        continue_training = False
    
    args = Args()
    
    while True:
        print_menu()
        try:
            choice = input("\n🎯 Escolha uma opção (1-8): ").strip()
            
            if choice == '1':
                # Treinamento novo
                args.continue_training = False
                should_exit = main_continuous_training(args)
                if should_exit:
                    break
                    
            elif choice == '2':
                # Continuar treinamento
                args.continue_training = True
                should_exit = main_continuous_training(args)
                if should_exit:
                    break
                    
            elif choice == '3':
                # Demonstrar melhor modelo
                model_manager = ModelManager()
                best_model = model_manager.load_best_model()
                if best_model:
                    model_manager.print_model_info(best_model)
                    demo_best_individual(best_model, duration=15, speed=10)
                else:
                    print("❌ Nenhum modelo salvo encontrado!")
                    
            elif choice == '4':
                list_saved_models()
                
            elif choice == '5':
                test_specific_model()
                
            elif choice == '6':
                export_best_model()
                
            elif choice == '7':
                advanced_settings()
                
            elif choice == '8':
                print("\n👋 Saindo... Até logo!")
                break
                
            else:
                print("❌ Opção inválida. Tente novamente.")
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrompido pelo usuário. Saindo...")
            break
            
        except Exception as e:
            print(f"\n❌ Erro inesperado: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()