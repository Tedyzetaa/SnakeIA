#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import glob
import numpy as np
from datetime import datetime

try:
    from config import MODEL_CONFIG
    from neural_network import NeuralNetwork
except ImportError:
    # Configurações padrão caso import falhe
    MODEL_CONFIG = {
        'save_dir': 'saved_models',
        'model_format': 'json',
        'auto_save_frequency': 10,
        'max_saved_models': 5
    }


class ModelManager:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir or MODEL_CONFIG['save_dir']
        self.model_format = MODEL_CONFIG['model_format']
        self.max_saved_models = MODEL_CONFIG['max_saved_models']
        self.tkinter_available = self.check_tkinter_available()
        
        # Cria diretório se não existir
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"✅ Gerenciador de modelos inicializado: {self.save_dir}")

    def check_tkinter_available(self):
        """Verifica se Tkinter está disponível para diálogos gráficos"""
        try:
            import tkinter as tk
            from tkinter import filedialog
            return True
        except ImportError:
            print("⚠️  Tkinter não disponível. Diálogos gráficos desativados.")
            return False

    def generate_model_filename(self, generation=None, fitness=None, prefix="snake_ai"):
        """Gera um nome de arquivo para o modelo"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if generation is not None and fitness is not None:
            filename = f"{prefix}_gen{generation:04d}_fit{fitness:.2f}_{timestamp}"
        else:
            filename = f"{prefix}_{timestamp}"
        
        if self.model_format == 'json':
            return os.path.join(self.save_dir, f"{filename}.json")
        else:
            return os.path.join(self.save_dir, f"{filename}.pkl")
    
    def save_model(self, neural_network, generation=None, fitness=None, description=""):
        """Salva um modelo com metadados"""
        try:
            if fitness is not None:
                neural_network.fitness = fitness
            
            filename = self.generate_model_filename(generation, fitness)
            success = neural_network.save(filename, self.model_format)
            
            if not success:
                return None
            
            # Salva metadados adicionais
            metadata = {
                'description': description,
                'generation': generation,
                'fitness': fitness,
                'save_time': datetime.now().isoformat(),
                'architecture': f"{neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}"
            }
            
            metadata_file = filename.replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self._cleanup_old_models()
            return filename
            
        except Exception as e:
            print(f"❌ Erro ao salvar modelo: {e}")
            return None

    def export_model(self, neural_network, export_format="all", filename=None):
        """Exporta a rede neural (mantém compatibilidade)"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"snake_ai_export_{timestamp}"
        else:
            base_filename = filename
        
        export_dir = "exported_models"
        return self.export_model_to_path(neural_network, export_format, base_filename, export_dir)

    def export_model_with_dialog(self, neural_network, export_format="all", default_name=None):
        """Exporta a rede neural permitindo que o usuário escolha o local"""
        if not self.tkinter_available:
            print("❌ Tkinter não disponível. Usando método CLI...")
            return self.export_model_with_cli(neural_network, export_format, default_name)
        
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            # Cria janela Tkinter oculta
            root = tk.Tk()
            root.withdraw()  # Esconde a janela principal
            root.attributes('-topmost', True)  # Mantém no topo
            
            # Sugere um nome padrão
            if default_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                default_name = f"snake_ai_export_{timestamp}"
            
            # Pergunta ao usuário onde salvar
            print("📁 Selecione a pasta onde deseja salvar os arquivos...")
            folder_path = filedialog.askdirectory(
                title="Selecione a pasta de destino",
                initialdir=os.getcwd()
            )
            
            if not folder_path:
                print("❌ Exportação cancelada pelo usuário.")
                root.destroy()
                return []
            
            # Pergunta pelo nome base do arquivo
            user_filename = filedialog.asksaveasfilename(
                title="Digite o nome base para os arquivos (sem extensão)",
                initialdir=folder_path,
                initialfile=default_name,
                defaultextension="",
                filetypes=[("Todos os arquivos", "*.*")]
            )
            
            if not user_filename:
                print("❌ Exportação cancelada pelo usuário.")
                root.destroy()
                return []
            
            # Extrai o nome base sem extensão
            base_name = os.path.splitext(os.path.basename(user_filename))[0]
            if not base_name:
                base_name = default_name
                
            export_dir = folder_path
            
            print(f"💾 Salvando em: {export_dir}")
            print(f"📄 Nome base: {base_name}")
            
            root.destroy()
            
            # Usa o método de exportação existente com o caminho escolhido
            return self.export_model_to_path(neural_network, export_format, base_name, export_dir)
            
        except Exception as e:
            print(f"❌ Erro no diálogo gráfico: {e}")
            print("🔄 Usando método CLI...")
            return self.export_model_with_cli(neural_network, export_format, default_name)

    def export_model_with_cli(self, neural_network, export_format="all", default_name=None):
        """Exporta usando interface de linha de comando"""
        if default_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"snake_ai_export_{timestamp}"
        
        filename, export_dir = self.get_custom_export_path_cli(default_name)
        return self.export_model_to_path(neural_network, export_format, filename, export_dir)

    def get_custom_export_path_cli(self, default_name):
        """Obtém caminho personalizado via linha de comando"""
        print(f"\n📁 Exportação Personalizada")
        print(f"📍 Local atual: {os.getcwd()}")
        
        # Mostra algumas opções comuns
        common_paths = [
            "1. Desktop (diretamente)",
            "2. Documents/snake_ai_exports", 
            "3. Pasta atual (exported_models/)",
            "4. Outro caminho personalizado"
        ]
        
        for option in common_paths:
            print(f"   {option}")
        
        choice = input("\n🎯 Escolha o destino (1-4): ").strip()
        
        if choice == '1':
            export_dir = os.path.join(os.path.expanduser("~"), "Desktop")
        elif choice == '2':
            export_dir = os.path.join(os.path.expanduser("~"), "Documents", "snake_ai_exports")
        elif choice == '3':
            export_dir = "exported_models"
        elif choice == '4':
            custom_path = input("📁 Digite o caminho completo: ").strip()
            export_dir = custom_path if custom_path else "exported_models"
        else:
            print("⚠️  Opção inválida. Usando pasta padrão.")
            export_dir = "exported_models"
        
        # Cria o diretório se não existir
        os.makedirs(export_dir, exist_ok=True)
        
        # Pede nome do arquivo
        filename = input(f"💾 Nome do arquivo (Enter para '{default_name}'): ").strip()
        if not filename:
            filename = default_name
        
        return filename, export_dir

    def export_model_to_path(self, neural_network, export_format, base_name, export_dir):
        """Versão modificada do export_model que aceita caminho personalizado"""
        try:
            # Garante que o diretório existe
            os.makedirs(export_dir, exist_ok=True)
            
            print(f"🔍 Iniciando exportação para: {export_dir}")
            print(f"📄 Nome base: {base_name}")
            print(f"🎯 Formato: {export_format}")
            
            exported_files = []
            
            # Exportação em formato JSON simples
            if export_format in ["json", "all"]:
                json_data = {
                    'input_nodes': neural_network.input_nodes,
                    'hidden_nodes': neural_network.hidden_nodes,
                    'output_nodes': neural_network.output_nodes,
                    'weights_ih': neural_network.weights_ih.tolist(),
                    'weights_ho': neural_network.weights_ho.tolist(),
                    'bias_h': neural_network.bias_h.tolist(),
                    'bias_o': neural_network.bias_o.tolist(),
                    'fitness': neural_network.fitness,
                    'creation_date': datetime.now().isoformat(),
                    'metadata': {
                        'total_parameters': len(neural_network.get_weights()),
                        'activation_function': 'tanh'
                    }
                }
                
                json_filename = os.path.join(export_dir, f"{base_name}.json")
                print(f"💾 Salvando JSON: {json_filename}")
                
                try:
                    with open(json_filename, 'w', encoding='utf-8') as f:
                        json.dump(json_data, f, indent=2, ensure_ascii=False)
                    
                    # Verifica se o arquivo foi criado
                    if os.path.exists(json_filename):
                        file_size = os.path.getsize(json_filename)
                        print(f"✅ JSON criado: {file_size} bytes")
                        exported_files.append(json_filename)
                    else:
                        print(f"❌ ERRO: Arquivo JSON não foi criado!")
                        
                except Exception as e:
                    print(f"❌ Erro ao salvar JSON: {e}")
            
            # Exportação em formato NumPy
            if export_format in ["numpy", "all"]:
                try:
                    np_data = {
                        'weights_ih': neural_network.weights_ih,
                        'weights_ho': neural_network.weights_ho,
                        'bias_h': neural_network.bias_h,
                        'bias_o': neural_network.bias_o,
                        'architecture': np.array([
                            neural_network.input_nodes,
                            neural_network.hidden_nodes, 
                            neural_network.output_nodes
                        ])
                    }
                    
                    np_filename = os.path.join(export_dir, f"{base_name}.npz")
                    print(f"💾 Salvando NumPy: {np_filename}")
                    
                    np.savez(np_filename, **np_data)
                    
                    if os.path.exists(np_filename):
                        file_size = os.path.getsize(np_filename)
                        print(f"✅ NumPy criado: {file_size} bytes")
                        exported_files.append(np_filename)
                    else:
                        print(f"❌ ERRO: Arquivo NumPy não foi criado!")
                        
                except Exception as e:
                    print(f"❌ Erro ao salvar NumPy: {e}")
            
            # Exportação em formato binário
            if export_format in ["binary", "all"]:
                try:
                    weights = neural_network.get_weights()
                    binary_filename = os.path.join(export_dir, f"{base_name}.bin")
                    print(f"💾 Salvando binário: {binary_filename}")
                    
                    with open(binary_filename, 'wb') as f:
                        np.array([neural_network.input_nodes, neural_network.hidden_nodes, 
                                 neural_network.output_nodes], dtype=np.int32).tofile(f)
                        weights.astype(np.float32).tofile(f)
                    
                    if os.path.exists(binary_filename):
                        file_size = os.path.getsize(binary_filename)
                        print(f"✅ Binário criado: {file_size} bytes")
                        exported_files.append(binary_filename)
                    else:
                        print(f"❌ ERRO: Arquivo binário não foi criado!")
                    
                    # Cabeçalho C++
                    header_filename = os.path.join(export_dir, f"{base_name}.h")
                    self._create_cpp_header(neural_network, header_filename, base_name)
                    
                    if os.path.exists(header_filename):
                        print(f"✅ Cabeçalho C++ criado")
                        exported_files.append(header_filename)
                    else:
                        print(f"❌ ERRO: Cabeçalho C++ não foi criado!")
                        
                except Exception as e:
                    print(f"❌ Erro ao salvar binário: {e}")
            
            # Exportação em formato Python
            if export_format in ["python", "all"]:
                try:
                    python_filename = os.path.join(export_dir, f"{base_name}.py")
                    print(f"💾 Salvando módulo Python: {python_filename}")
                    
                    self._create_python_module(neural_network, python_filename, base_name)
                    
                    if os.path.exists(python_filename):
                        file_size = os.path.getsize(python_filename)
                        print(f"✅ Módulo Python criado: {file_size} bytes")
                        exported_files.append(python_filename)
                    else:
                        print(f"❌ ERRO: Módulo Python não foi criado!")
                        
                except Exception as e:
                    print(f"❌ Erro ao salvar módulo Python: {e}")
            
            # Cria um arquivo README
            try:
                readme_filename = os.path.join(export_dir, f"README_{base_name}.txt")
                print(f"💾 Criando README: {readme_filename}")
                
                self._create_readme(neural_network, readme_filename, exported_files)
                
                if os.path.exists(readme_filename):
                    print(f"✅ README criado")
                    exported_files.append(readme_filename)
                else:
                    print(f"❌ ERRO: README não foi criado!")
                    
            except Exception as e:
                print(f"❌ Erro ao criar README: {e}")
            
            # Verificação final
            print(f"\n🔍 VERIFICAÇÃO FINAL:")
            print(f"📁 Diretório: {export_dir}")
            print(f"📊 Total de arquivos exportados: {len(exported_files)}")
            
            for file in exported_files:
                exists = os.path.exists(file)
                status = "✅ EXISTE" if exists else "❌ FALTANDO"
                size = os.path.getsize(file) if exists else 0
                print(f"   {status}: {os.path.basename(file)} ({size} bytes)")
            
            if exported_files:
                print(f"✅ Exportação concluída! {len(exported_files)} arquivos criados em '{export_dir}'")
            else:
                print("❌ Nenhum arquivo foi exportado com sucesso!")
                
            return exported_files
            
        except Exception as e:
            print(f"❌ Erro crítico na exportação: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _create_cpp_header(self, neural_network, filename, model_name):
        """Cria um arquivo de cabeçalho C++ para uso em outros projetos"""
        try:
            weights = neural_network.get_weights()
            
            header_content = f'''// Snake AI Neural Network - Auto-generated header
// Model: {model_name}
// Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
// Fitness: {neural_network.fitness:.2f}
// Export date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

#ifndef SNAKE_AI_{model_name.upper()}_H
#define SNAKE_AI_{model_name.upper()}_H

#include <vector>
#include <cmath>

class SnakeAI {{
private:
    // Network architecture
    static const int INPUT_NODES = {neural_network.input_nodes};
    static const int HIDDEN_NODES = {neural_network.hidden_nodes};
    static const int OUTPUT_NODES = {neural_network.output_nodes};
    
    // Weights and biases
    float weights_ih[HIDDEN_NODES][INPUT_NODES] = {self._format_cpp_array(neural_network.weights_ih)};
    float weights_ho[OUTPUT_NODES][HIDDEN_NODES] = {self._format_cpp_array(neural_network.weights_ho)};
    float bias_h[HIDDEN_NODES] = {self._format_cpp_array(neural_network.bias_h.flatten())};
    float bias_o[OUTPUT_NODES] = {self._format_cpp_array(neural_network.bias_o.flatten())};
    
    // Activation function (tanh)
    float tanh_activation(float x) {{
        return std::tanh(x);
    }}

public:
    // Predict function
    int predict(const float input[INPUT_NODES]) {{
        float hidden[HIDDEN_NODES] = {{0}};
        float output[OUTPUT_NODES] = {{0}};
        
        // Input to hidden layer
        for (int i = 0; i < HIDDEN_NODES; i++) {{
            for (int j = 0; j < INPUT_NODES; j++) {{
                hidden[i] += input[j] * weights_ih[i][j];
            }}
            hidden[i] += bias_h[i];
            hidden[i] = tanh_activation(hidden[i]);
        }}
        
        // Hidden to output layer
        for (int i = 0; i < OUTPUT_NODES; i++) {{
            for (int j = 0; j < HIDDEN_NODES; j++) {{
                output[i] += hidden[j] * weights_ho[i][j];
            }}
            output[i] += bias_o[i];
            output[i] = tanh_activation(output[i]);
        }}
        
        // Find best action
        int best_action = 0;
        float best_value = output[0];
        for (int i = 1; i < OUTPUT_NODES; i++) {{
            if (output[i] > best_value) {{
                best_value = output[i];
                best_action = i;
            }}
        }}
        
        return best_action;
    }}
    
    // Get network info
    void getInfo(int& input_nodes, int& hidden_nodes, int& output_nodes) {{
        input_nodes = INPUT_NODES;
        hidden_nodes = HIDDEN_NODES;
        output_nodes = OUTPUT_NODES;
    }}
}};

#endif // SNAKE_AI_{model_name.upper()}_H
'''
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(header_content)
                
        except Exception as e:
            print(f"❌ Erro ao criar cabeçalho C++: {e}")

    def _format_cpp_array(self, array):
        """Formata um array numpy para sintaxe C++"""
        try:
            if len(array.shape) == 1:
                return "{" + ", ".join(f"{x:.6f}f" for x in array) + "}"
            else:
                rows = []
                for row in array:
                    rows.append("{" + ", ".join(f"{x:.6f}f" for x in row) + "}")
                return "{" + ", ".join(rows) + "}"
        except:
            return "{}"

    def _create_python_module(self, neural_network, filename, model_name):
        """Cria um módulo Python independente"""
        try:
            module_content = f'''#!/usr/bin/env python3
"""
Snake AI Neural Network - Auto-generated module
Model: {model_name}
Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
Fitness: {neural_network.fitness:.2f}
Export date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""

import numpy as np

class SnakeAI:
    def __init__(self):
        self.input_nodes = {neural_network.input_nodes}
        self.hidden_nodes = {neural_network.hidden_nodes}
        self.output_nodes = {neural_network.output_nodes}
        self.fitness = {neural_network.fitness}
        
        # Initialize weights from trained model
        self.weights_ih = np.array({neural_network.weights_ih.tolist()})
        self.weights_ho = np.array({neural_network.weights_ho.tolist()})
        self.bias_h = np.array({neural_network.bias_h.tolist()})
        self.bias_o = np.array({neural_network.bias_o.tolist()})
    
    def predict(self, inputs):
        """Make prediction based on input state"""
        inputs = np.array(inputs, ndmin=2).T
        
        # Hidden layer
        hidden = np.dot(self.weights_ih, inputs) + self.bias_h
        hidden = np.tanh(hidden)
        
        # Output layer  
        output = np.dot(self.weights_ho, hidden) + self.bias_o
        output = np.tanh(output)
        
        return np.argmax(output.flatten())
    
    def get_info(self):
        """Get network information"""
        return {{
            'architecture': f"{neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}",
            'fitness': {neural_network.fitness},
            'total_parameters': {len(neural_network.get_weights())}
        }}

# Usage example:
if __name__ == "__main__":
    # Create AI instance
    ai = SnakeAI()
    
    # Example input (24 features as in Snake game)
    example_input = [0] * 24
    
    # Get prediction
    action = ai.predict(example_input)
    print(f"Predicted action: {{action}}")
    print(f"Model info: {{ai.get_info()}}")
'''
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(module_content)
                
        except Exception as e:
            print(f"❌ Erro ao criar módulo Python: {e}")

    def _create_readme(self, neural_network, filename, exported_files):
        """Cria arquivo README com instruções"""
        try:
            readme_content = f'''Snake AI Neural Network Export
===============================

Model Information:
------------------
- Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
- Fitness: {neural_network.fitness:.2f}
- Total Parameters: {len(neural_network.get_weights())}
- Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Exported Files:
---------------
{chr(10).join(f"- {os.path.basename(f)}" for f in exported_files)}

Usage Instructions:
------------------

1. JSON Format:
   - Contains weights in JSON format
   - Easy to read and parse in any language
   - Use for web applications or simple integrations

2. NumPy Format (.npz):
   - Load in Python: data = np.load('file.npz')
   - Access weights: data['weights_ih'], data['weights_ho'], etc.
   - Best for Python applications

3. Binary Format:
   - Raw binary data for maximum performance
   - First 12 bytes: architecture (3 x int32)
   - Remaining: weights as float32
   - Ideal for C++/embedded systems

4. C++ Header:
   - Ready-to-use C++ class
   - Simply include in your C++ project
   - Use: SnakeAI ai; int action = ai.predict(input_array);

5. Python Module:
   - Standalone Python class
   - No dependencies except NumPy
   - Use: from model import SnakeAI; ai = SnakeAI()

Input Format (24 features):
---------------------------
The neural network expects 24 input features representing the game state:
- 4 features: Food direction (left, right, up, down)
- 4 features: Current snake direction  
- 16 features: Danger detection in 8 directions (wall/body for each direction)

Output Actions (4 possible):
---------------------------
0: Move LEFT
1: Move RIGHT  
2: Move UP
3: Move DOWN

Notes:
------
- Activation function: tanh for both hidden and output layers
- Use argmax on output to get the best action
- Inputs should be normalized (0 or 1)
'''
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(readme_content)
                
        except Exception as e:
            print(f"❌ Erro ao criar README: {e}")

    def load_latest_model(self):
        """Carrega o modelo mais recente"""
        models = self.list_saved_models()
        
        if not models:
            print("📭 Nenhum modelo salvo encontrado.")
            return None
        
        # Retorna o primeiro da lista (já ordenado por fitness)
        return NeuralNetwork.load(models[0]['filename'])

    def load_best_model(self):
        """Carrega o modelo com melhor fitness"""
        models = self.list_saved_models()
        if not models:
            return None
        
        # A lista já está ordenada por fitness (decrescente)
        best_model = models[0]
        return NeuralNetwork.load(best_model['filename'])

    def load_model_by_index(self, index):
        """Carrega um modelo pelo índice na lista"""
        models = self.list_saved_models()
        if not models or index < 0 or index >= len(models):
            return None
        
        return NeuralNetwork.load(models[index]['filename'])

    def list_saved_models(self):
        """Lista todos os modelos salvos"""
        if self.model_format == 'json':
            pattern = os.path.join(self.save_dir, "*.json")
        else:
            pattern = os.path.join(self.save_dir, "*.pkl")
        
        model_files = glob.glob(pattern)
        
        # Filtra apenas arquivos de modelo (não metadata)
        model_files = [f for f in model_files if not f.endswith('_metadata.json')]
        
        models = []
        for model_file in model_files:
            try:
                # Tenta carregar metadados
                metadata_file = model_file.replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                if os.path.exists(metadata_file):
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                else:
                    # Se não há metadados, tenta carregar o modelo para obter informações
                    try:
                        nn = NeuralNetwork.load(model_file)
                        if nn:
                            metadata = {
                                'fitness': nn.fitness,
                                'generation': 'unknown',
                                'description': 'No metadata',
                                'architecture': f"{nn.input_nodes}-{nn.hidden_nodes}-{nn.output_nodes}"
                            }
                        else:
                            metadata = {
                                'fitness': 0.0,
                                'generation': 'unknown',
                                'description': 'No metadata',
                                'architecture': 'unknown'
                            }
                    except:
                        metadata = {
                            'fitness': 0.0,
                            'generation': 'unknown',
                            'description': 'No metadata',
                            'architecture': 'unknown'
                        }
                
                models.append({
                    'filename': model_file,
                    'fitness': metadata.get('fitness', 0.0),
                    'generation': metadata.get('generation', 'unknown'),
                    'description': metadata.get('description', ''),
                    'architecture': metadata.get('architecture', 'unknown'),
                    'file_size': os.path.getsize(model_file),
                    'modified_time': os.path.getmtime(model_file)
                })
            except Exception as e:
                print(f"⚠️  Erro ao processar modelo {model_file}: {e}")
        
        # Ordena por fitness (decrescente)
        return sorted(models, key=lambda x: x['fitness'], reverse=True)

    def _cleanup_old_models(self):
        """Remove modelos antigos mantendo apenas os mais recentes"""
        try:
            models = self.list_saved_models()
            if len(models) <= self.max_saved_models:
                return
            
            print(f"🧹 Limpando modelos antigos (mantendo {self.max_saved_models} melhores)...")
            
            # Mantém os modelos com melhor fitness
            models_to_keep = models[:self.max_saved_models]
            models_to_delete = models[self.max_saved_models:]
            
            for model in models_to_delete:
                try:
                    os.remove(model['filename'])
                    # Remove também o arquivo de metadados
                    metadata_file = model['filename'].replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                    if os.path.exists(metadata_file):
                        os.remove(metadata_file)
                    print(f"🗑️  Modelo antigo removido: {os.path.basename(model['filename'])}")
                except Exception as e:
                    print(f"⚠️  Erro ao remover modelo {model['filename']}: {e}")
                    
        except Exception as e:
            print(f"⚠️  Erro na limpeza de modelos: {e}")

    def print_model_info(self, neural_network):
        """Imprime informações sobre o modelo"""
        try:
            info = neural_network.get_info()
            print("\n" + "="*50)
            print("📊 INFORMAÇÕES DO MODELO")
            print("="*50)
            print(f"🏗️  Arquitetura: {info['architecture']}")
            print(f"🔢 Total de parâmetros: {info['total_parameters']}")
            print(f"🎯 Fitness: {info['fitness']:.2f}")
            print(f"📅 Data de criação: {info['creation_date']}")
            print(f"📈 Estatísticas dos pesos:")
            print(f"   📊 Média: {info['weight_stats']['mean']:.4f}")
            print(f"   📐 Desvio padrão: {info['weight_stats']['std']:.4f}")
            print(f"   📉 Mínimo: {info['weight_stats']['min']:.4f}")
            print(f"   📈 Máximo: {info['weight_stats']['max']:.4f}")
            print("="*50)
        except Exception as e:
            print(f"❌ Erro ao exibir informações do modelo: {e}")

    def get_model_count(self):
        """Retorna o número de modelos salvos"""
        models = self.list_saved_models()
        return len(models)

    def delete_all_models(self):
        """Remove todos os modelos salvos"""
        try:
            models = self.list_saved_models()
            if not models:
                print("📭 Nenhum modelo para remover.")
                return
            
            confirm = input(f"⚠️  Tem certeza que deseja remover TODOS os {len(models)} modelos? (s/N): ").strip().lower()
            if confirm != 's':
                print("✅ Operação cancelada.")
                return
            
            for model in models:
                try:
                    os.remove(model['filename'])
                    metadata_file = model['filename'].replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                    if os.path.exists(metadata_file):
                        os.remove(metadata_file)
                    print(f"🗑️  Removido: {os.path.basename(model['filename'])}")
                except Exception as e:
                    print(f"⚠️  Erro ao remover {model['filename']}: {e}")
            
            print("✅ Todos os modelos foram removidos!")
            
        except Exception as e:
            print(f"❌ Erro ao remover modelos: {e}")


# Teste simples
if __name__ == "__main__":
    print("🧪 Teste do Gerenciador de Modelos...")
    manager = ModelManager()
    
    # Testa listagem
    models = manager.list_saved_models()
    print(f"📁 Modelos encontrados: {len(models)}")